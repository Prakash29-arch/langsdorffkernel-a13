// SPDX-License-Identifier: GPL-2.0
/*
 * Per-uid app launch readahead record and replay.
 *
 * While a launch is in progress, the readahead windows issued on behalf
 * of the launching uid are remembered as (sb dev, ino, i_generation,
 * page range). The next time the same uid is a cold launch, the ranges
 * are replayed as readahead from an unbound worker.
 *
 * A launch begins when the framework moves a thread group leader of an
 * app uid into the cpuset named "top-app" and ends in app_learn. A
 * process is cold if it is younger than cold_age_ms or its uid was
 * specialised from zygote within that time (pre-forked processes are
 * old at specialisation). The specialisation only starts the recording.
 *
 * Nothing is pinned between launches. Files are re-resolved at replay
 * time through the filesystem's export_operations, which validates the
 * inode number against the generation, so a deleted or replaced file
 * is dropped from the record instead of being read.
 */

#include <linux/app_prefetch.h>
#include <linux/bitmap.h>
#include <linux/cred.h>
#include <linux/exportfs.h>
#include <linux/fs.h>
#include <linux/fscrypt.h>
#include <linux/fsverity.h>
#include <linux/jiffies.h>
#include <linux/ktime.h>
#include <linux/kobject.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/pagemap.h>
#include <linux/rcupdate.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/sort.h>
#include <linux/spinlock.h>
#include <linux/string.h>
#include <linux/sysfs.h>
#include <linux/workqueue.h>
#include "internal.h"
#include "app_learn.h"

#define AP_UID_MIN		10000
#define AP_UID_MAX		19999
#define AP_MAX_UIDS		32
#define AP_REC_FILES		256
#define AP_ENTRY_FILES		512
#define AP_MAX_RANGES		4096
#define AP_MAP_MAX		(AP_ENTRY_FILES + AP_REC_FILES)
#define AP_CHUNK_PAGES		128

struct ap_file {
	dev_t dev;
	u32 ino;
	u32 gen;
};

struct ap_range {
	u32 file;
	u32 start;
	u32 nr;
};

struct ap_entry {
	struct list_head lru;
	uid_t uid;
	u32 nr_files;
	u32 nr_ranges;
	u32 launches;
	struct ap_learn learn;
	struct ap_file *files;
	struct ap_range *ranges;
};

struct ap_job {
	struct work_struct work;
	uid_t uid;
};

struct ap_open {
	struct super_block *sb;
	struct dentry *dentry;
	struct inode *inode;
};

/* Defined in fs/super.c, declared only in fs/internal.h */
extern struct super_block *user_get_super(dev_t dev);

static bool enable = true;
module_param(enable, bool, 0644);
MODULE_PARM_DESC(enable, "record and replay launch readahead");

static unsigned int max_kb = 65536;
module_param(max_kb, uint, 0644);
MODULE_PARM_DESC(max_kb, "readahead budget per launch");

static unsigned int min_avail_kb = 196608;
module_param(min_avail_kb, uint, 0644);
MODULE_PARM_DESC(min_avail_kb, "do not replay below this available memory");

static unsigned int replay_ms = 3000;
module_param(replay_ms, uint, 0644);
MODULE_PARM_DESC(replay_ms, "replay deadline after the launch trigger");

static unsigned int record_ms = 3000;
module_param(record_ms, uint, 0644);
MODULE_PARM_DESC(record_ms, "recording window after the launch trigger");

static char parent_comm[TASK_COMM_LEN] = "main";
module_param_string(parent_comm, parent_comm, sizeof(parent_comm), 0644);
MODULE_PARM_DESC(parent_comm, "zygote comm; empty disables the check");

static unsigned int cold_age_ms = 2000;
module_param(cold_age_ms, uint, 0644);
MODULE_PARM_DESC(cold_age_ms, "process age or time since specialisation below which a top-app move is a cold launch");

unsigned int app_prefetch_rec_uid;

static DEFINE_SPINLOCK(rec_lock);

static struct {
	bool busy;
	u32 nr_files;
	u32 nr_ranges;
	u32 last_file;
	struct ap_file *files;
	struct ap_range *ranges;
} rec;

static DEFINE_MUTEX(ap_mutex);
static u32 ap_map[AP_MAP_MAX];
static LIST_HEAD(ap_lru);
static unsigned int ap_nr_entries;

static struct workqueue_struct *ap_wq;
static struct delayed_work rec_end_work;
static struct kobject *ap_kobj;
static bool ap_ready;
static uid_t last_uid;
static unsigned long last_jiffies;
static uid_t begin_uid;
static unsigned long begin_jiffies;

static atomic_long_t st_rec_sessions;
static atomic_long_t st_rec_busy;
static atomic_long_t st_rec_dropped;
static atomic_long_t st_replays;
static atomic_long_t st_replay_pages;
static atomic_long_t st_dead_files;
static atomic_long_t st_nokey;
static atomic_long_t st_stop_time;
static atomic_long_t st_stop_mem;
static atomic_long_t st_launch[AP_ST_NR];

void ap_launch_stat_inc(enum ap_launch_stat which)
{
	atomic_long_inc(&st_launch[which]);
}

static bool ap_exportable(struct super_block *sb)
{
	const struct export_operations *op = sb->s_export_op;

	return op && op->fh_to_dentry && !op->encode_fh;
}

static bool ap_file_eq(const struct ap_file *a, const struct ap_file *b)
{
	return a->dev == b->dev && a->ino == b->ino && a->gen == b->gen;
}

static int ap_file_idx(struct ap_file *files, u32 *nr, u32 max,
		       const struct ap_file *key)
{
	u32 i;

	for (i = 0; i < *nr; i++)
		if (ap_file_eq(&files[i], key))
			return i;
	if (*nr >= max)
		return -1;
	files[*nr] = *key;
	return (*nr)++;
}

static int ap_cmp(const void *a, const void *b)
{
	const struct ap_range *x = a, *y = b;

	if (x->file != y->file)
		return x->file < y->file ? -1 : 1;
	if (x->start != y->start)
		return x->start < y->start ? -1 : 1;
	return 0;
}

/* Sort, coalesce, drop dead files (dev == 0), renumber; ap_mutex held. */
static void ap_normalize(struct ap_file *files, u32 *nf, struct ap_range *r,
			 u32 *nr)
{
	u32 *map = ap_map;
	u32 i, o = 0, n = 0;

	sort(r, *nr, sizeof(*r), ap_cmp, NULL);
	for (i = 0; i < *nr; i++) {
		u64 end = (u64)r[i].start + r[i].nr;

		if (!files[r[i].file].dev)
			continue;
		if (o && r[o - 1].file == r[i].file &&
		    r[i].start <= (u64)r[o - 1].start + r[o - 1].nr) {
			if (end > (u64)r[o - 1].start + r[o - 1].nr)
				r[o - 1].nr = end - r[o - 1].start;
			continue;
		}
		r[o++] = r[i];
	}
	if (o > AP_MAX_RANGES)
		o = AP_MAX_RANGES;

	memset(map, 0xff, *nf * sizeof(*map));
	for (i = 0; i < o; i++) {
		u32 f = r[i].file;

		if (map[f] == U32_MAX) {
			if (n >= AP_ENTRY_FILES) {
				o = i;
				break;
			}
			map[f] = n;
			files[n++] = files[f];
		}
		r[i].file = map[f];
	}
	*nf = n;
	*nr = o;
}

static struct ap_entry *ap_find(uid_t uid)
{
	struct ap_entry *e;

	list_for_each_entry(e, &ap_lru, lru)
		if (e->uid == uid)
			return e;
	return NULL;
}

static void ap_free_entry(struct ap_entry *e)
{
	list_del(&e->lru);
	ap_nr_entries--;
	kvfree(e->files);
	kvfree(e->ranges);
	kfree(e);
}

static struct ap_entry *ap_new(uid_t uid)
{
	struct ap_entry *e;

	if (ap_nr_entries >= AP_MAX_UIDS)
		ap_free_entry(list_last_entry(&ap_lru, struct ap_entry, lru));

	e = kzalloc(sizeof(*e), GFP_KERNEL);
	if (!e)
		return NULL;
	e->uid = uid;
	ap_learn_init_entry(&e->learn);
	list_add(&e->lru, &ap_lru);
	ap_nr_entries++;
	return e;
}

static void ap_merge(uid_t uid, const struct ap_file *nfiles, u32 nnf,
		     const struct ap_range *nranges, u32 nnr)
{
	struct ap_file *files;
	struct ap_range *ranges;
	struct ap_entry *e;
	u32 map[AP_REC_FILES];
	u32 nf, nr, i;

	mutex_lock(&ap_mutex);
	e = ap_find(uid);
	if (!e)
		e = ap_new(uid);
	if (!e)
		goto out;

	files = kvmalloc_array(e->nr_files + nnf, sizeof(*files), GFP_KERNEL);
	ranges = kvmalloc_array(e->nr_ranges + nnr, sizeof(*ranges),
				GFP_KERNEL);
	if (!files || !ranges) {
		kvfree(files);
		kvfree(ranges);
		goto out;
	}

	nf = e->nr_files;
	nr = e->nr_ranges;
	memcpy(files, e->files, nf * sizeof(*files));
	memcpy(ranges, e->ranges, nr * sizeof(*ranges));

	for (i = 0; i < nnf; i++)
		map[i] = ap_file_idx(files, &nf, nf + nnf, &nfiles[i]);
	for (i = 0; i < nnr; i++) {
		ranges[nr] = nranges[i];
		ranges[nr].file = map[nranges[i].file];
		nr++;
	}
	ap_normalize(files, &nf, ranges, &nr);

	kvfree(e->files);
	kvfree(e->ranges);
	e->files = files;
	e->ranges = ranges;
	e->nr_files = nf;
	e->nr_ranges = nr;
	e->launches++;
	list_move(&e->lru, &ap_lru);
out:
	mutex_unlock(&ap_mutex);
}

static void ap_purge_dead(uid_t uid, const struct ap_file *snap,
			  const unsigned long *dead, u32 nf)
{
	struct ap_entry *e;
	u32 i;
	int idx;

	mutex_lock(&ap_mutex);
	e = ap_find(uid);
	if (!e)
		goto out;
	for_each_set_bit(i, dead, nf) {
		idx = ap_file_idx(e->files, &e->nr_files, 0, &snap[i]);
		if (idx >= 0)
			e->files[idx].dev = 0;
	}
	ap_normalize(e->files, &e->nr_files, e->ranges, &e->nr_ranges);
out:
	mutex_unlock(&ap_mutex);
}

static void ap_rec_finish(struct work_struct *work)
{
	uid_t uid;
	u32 nf, nr;

	spin_lock(&rec_lock);
	uid = READ_ONCE(app_prefetch_rec_uid);
	WRITE_ONCE(app_prefetch_rec_uid, 0);
	nf = rec.nr_files;
	nr = rec.nr_ranges;
	spin_unlock(&rec_lock);

	if (uid && nr)
		ap_merge(uid, rec.files, nf, rec.ranges, nr);

	spin_lock(&rec_lock);
	rec.busy = false;
	spin_unlock(&rec_lock);
}

static bool ap_rec_start(uid_t uid)
{
	bool ok = false;

	spin_lock(&rec_lock);
	if (!rec.busy) {
		rec.busy = true;
		rec.nr_files = 0;
		rec.nr_ranges = 0;
		rec.last_file = 0;
		WRITE_ONCE(app_prefetch_rec_uid, uid);
		ok = true;
	}
	spin_unlock(&rec_lock);

	if (ok) {
		atomic_long_inc(&st_rec_sessions);
		queue_delayed_work(ap_wq, &rec_end_work,
				   msecs_to_jiffies(READ_ONCE(record_ms)));
	} else {
		atomic_long_inc(&st_rec_busy);
	}
	return ok;
}

void __app_prefetch_record(struct inode *inode, unsigned long index,
			   unsigned long nr)
{
	struct super_block *sb = inode->i_sb;
	struct ap_file key;
	struct ap_range *r;
	int f;

	if (__kuid_val(current_uid()) != READ_ONCE(app_prefetch_rec_uid))
		return;
	if (!S_ISREG(inode->i_mode) || inode->i_ino > U32_MAX ||
	    index >= U32_MAX || !nr || !ap_exportable(sb))
		return;
	if (nr > U32_MAX - index)
		nr = U32_MAX - index;

	key.dev = sb->s_dev;
	key.ino = inode->i_ino;
	key.gen = inode->i_generation;

	spin_lock(&rec_lock);
	if (!READ_ONCE(app_prefetch_rec_uid))
		goto out;

	if (rec.nr_files && ap_file_eq(&rec.files[rec.last_file], &key))
		f = rec.last_file;
	else
		f = ap_file_idx(rec.files, &rec.nr_files, AP_REC_FILES, &key);
	if (f < 0)
		goto drop;
	rec.last_file = f;

	if (rec.nr_ranges) {
		r = &rec.ranges[rec.nr_ranges - 1];
		if (r->file == f && index <= (u64)r->start + r->nr &&
		    index + nr >= r->start) {
			u64 start = min_t(u64, index, r->start);
			u64 end = max_t(u64, index + nr, (u64)r->start + r->nr);

			r->start = start;
			r->nr = end - start;
			goto out;
		}
	}
	if (rec.nr_ranges >= AP_MAX_RANGES)
		goto drop;

	r = &rec.ranges[rec.nr_ranges++];
	r->file = f;
	r->start = index;
	r->nr = nr;
	goto out;
drop:
	atomic_long_inc(&st_rec_dropped);
out:
	spin_unlock(&rec_lock);
}

static int ap_open_file(struct ap_open *o, const struct ap_file *f)
{
	struct fid fid = {};
	struct super_block *sb;
	struct dentry *d;
	struct inode *inode;

	sb = user_get_super(f->dev);
	if (!sb)
		return -ENOENT;
	if (!ap_exportable(sb))
		goto drop_sb;

	fid.i32.ino = f->ino;
	fid.i32.gen = f->gen;
	d = sb->s_export_op->fh_to_dentry(sb, &fid, 2, FILEID_INO32_GEN);
	if (IS_ERR_OR_NULL(d))
		goto drop_sb;

	inode = d_inode(d);
	if (!inode || !S_ISREG(inode->i_mode) || !inode->i_nlink ||
	    inode->i_generation != f->gen ||
	    !inode->i_mapping->a_ops->readahead) {
		dput(d);
		goto drop_sb;
	}

	/*
	 * A handle lookup skips what open() sets up: without the fscrypt key
	 * the read bios have no crypt context, and without the fs-verity info
	 * unverified pages would land in the page cache.
	 */
	if ((IS_ENCRYPTED(inode) && !fscrypt_has_encryption_key(inode)) ||
	    (IS_VERITY(inode) && !fsverity_active(inode))) {
		dput(d);
		drop_super(sb);
		return -ENOKEY;
	}

	o->sb = sb;
	o->dentry = d;
	o->inode = inode;
	return 0;
drop_sb:
	drop_super(sb);
	return -ENOENT;
}

static void ap_close_file(struct ap_open *o)
{
	if (!o->inode)
		return;
	dput(o->dentry);
	drop_super(o->sb);
	memset(o, 0, sizeof(*o));
}

static void ap_readahead(struct inode *inode, unsigned long start,
			 unsigned long nr)
{
	DEFINE_READAHEAD(ractl, NULL, inode->i_mapping, start);
	unsigned long size = DIV_ROUND_UP(i_size_read(inode), PAGE_SIZE);

	if (start >= size)
		return;
	nr = min(nr, size - start);

	while (nr) {
		unsigned long n = min_t(unsigned long, nr, AP_CHUNK_PAGES);

		ractl._index = start;
		do_page_cache_ra(&ractl, n, 0);
		start += n;
		nr -= n;
		cond_resched();
	}
}

static bool ap_low_mem(void)
{
	return (unsigned long)si_mem_available() <
	       ((unsigned long)READ_ONCE(min_avail_kb) >> (PAGE_SHIFT - 10));
}

static void ap_replay(struct work_struct *work)
{
	struct ap_job *job = container_of(work, struct ap_job, work);
	DECLARE_BITMAP(dead, AP_ENTRY_FILES);
	struct ap_open of = {};
	struct ap_file *files = NULL;
	struct ap_range *ranges = NULL;
	struct ap_entry *e;
	unsigned long deadline, budget, replayed = 0;
	unsigned int kb = READ_ONCE(max_kb);
	uid_t uid = job->uid;
	u32 nf = 0, nr = 0, i, cur = U32_MAX;
	bool any_dead = false, hit = false;
	int ret;

	kfree(job);
	bitmap_zero(dead, AP_ENTRY_FILES);

	mutex_lock(&ap_mutex);
	e = ap_find(uid);
	if (e && e->nr_ranges) {
		nf = e->nr_files;
		nr = e->nr_ranges;
		files = kvmalloc_array(nf, sizeof(*files), GFP_KERNEL);
		ranges = kvmalloc_array(nr, sizeof(*ranges), GFP_KERNEL);
		if (files && ranges) {
			memcpy(files, e->files, nf * sizeof(*files));
			memcpy(ranges, e->ranges, nr * sizeof(*ranges));
			kb = ap_learn_pf_kb(&e->learn, kb);
			list_move(&e->lru, &ap_lru);
		} else {
			nr = 0;
		}
	}
	mutex_unlock(&ap_mutex);

	if (!nr)
		goto out;

	atomic_long_inc(&st_replays);
	deadline = jiffies + msecs_to_jiffies(READ_ONCE(replay_ms));
	budget = ((unsigned long)kb << 10) >> PAGE_SHIFT;

	for (i = 0; i < nr; i++) {
		const struct ap_range *r = &ranges[i];
		unsigned long n;

		if (!READ_ONCE(enable))
			break;
		if (!budget) {
			hit = true;
			break;
		}
		if (time_after(jiffies, deadline)) {
			atomic_long_inc(&st_stop_time);
			break;
		}
		if (ap_low_mem()) {
			atomic_long_inc(&st_stop_mem);
			break;
		}

		if (r->file != cur) {
			ap_close_file(&of);
			cur = r->file;
			ret = ap_open_file(&of, &files[cur]);
			if (ret == -ENOKEY) {
				atomic_long_inc(&st_nokey);
			} else if (ret) {
				set_bit(cur, dead);
				any_dead = true;
			}
		}
		if (!of.inode)
			continue;

		n = min_t(unsigned long, r->nr, budget);
		if (n < r->nr)
			hit = true;
		ap_readahead(of.inode, r->start, n);
		budget -= n;
		replayed += n;
		atomic_long_add(n, &st_replay_pages);
	}
	ap_close_file(&of);
	ap_learn_replay_done(uid, replayed, hit);

	if (any_dead) {
		atomic_long_add(bitmap_weight(dead, AP_ENTRY_FILES),
				&st_dead_files);
		ap_purge_dead(uid, files, dead, nf);
	}
out:
	kvfree(files);
	kvfree(ranges);
}

#ifdef CONFIG_APP_LAUNCH_LEARN
bool ap_learn_entry_op(uid_t uid, bool create,
		       void (*op)(struct ap_learn *l, void *arg), void *arg)
{
	struct ap_entry *e;
	bool ok = false;

	mutex_lock(&ap_mutex);
	e = ap_find(uid);
	if (!e && create)
		e = ap_new(uid);
	if (e) {
		op(&e->learn, arg);
		ok = true;
	}
	mutex_unlock(&ap_mutex);
	return ok;
}

int ap_learn_foreach(char *buf, int len,
		     int (*fn)(char *buf, int len, uid_t uid,
			       const struct ap_learn *l))
{
	struct ap_entry *e;

	mutex_lock(&ap_mutex);
	list_for_each_entry(e, &ap_lru, lru)
		len += fn(buf, len, e->uid, &e->learn);
	mutex_unlock(&ap_mutex);
	return len;
}
#endif

static bool ap_parent_is_zygote(void)
{
	struct task_struct *p;
	bool ret;

	if (!parent_comm[0])
		return true;

	rcu_read_lock();
	p = rcu_dereference(current->real_parent);
	ret = !strncmp(p->comm, parent_comm, TASK_COMM_LEN);
	rcu_read_unlock();
	return ret;
}

static bool ap_launch_ok(uid_t uid)
{
	if (!READ_ONCE(ap_ready) || !READ_ONCE(enable))
		return false;
	return uid >= AP_UID_MIN && uid <= AP_UID_MAX;
}

void app_prefetch_uid_changed(void)
{
	uid_t uid = __kuid_val(current_uid());

	if (!ap_launch_ok(uid) || !ap_parent_is_zygote())
		return;

	if (uid == READ_ONCE(last_uid) &&
	    time_before(jiffies, READ_ONCE(last_jiffies) + 2 * HZ))
		return;
	WRITE_ONCE(last_uid, uid);
	WRITE_ONCE(last_jiffies, jiffies);

	ap_rec_start(uid);
}

static bool ap_is_cold(uid_t uid, struct task_struct *leader)
{
	unsigned int age_ms = READ_ONCE(cold_age_ms);

	if (ktime_get_ns() - leader->start_time <
	    (u64)age_ms * NSEC_PER_MSEC)
		return true;
	return uid == READ_ONCE(last_uid) &&
	       time_before(jiffies,
			   READ_ONCE(last_jiffies) + msecs_to_jiffies(age_ms));
}

/* Called from cpuset_attach() with cpuset locks held: must not sleep. */
void app_launch_begin(struct task_struct *leader)
{
	uid_t uid = __kuid_val(task_uid(leader));
	struct ap_job *job;
	bool cold;

	if (!ap_launch_ok(uid))
		return;

	if (uid == READ_ONCE(begin_uid) &&
	    time_before(jiffies, READ_ONCE(begin_jiffies) + 2 * HZ))
		return;
	WRITE_ONCE(begin_uid, uid);
	WRITE_ONCE(begin_jiffies, jiffies);

	cold = ap_is_cold(uid, leader);
	atomic_long_inc(&st_launch[cold ? AP_ST_COLD : AP_ST_WARM]);
	ap_learn_launch_begin(uid, leader, cold);
	if (!cold)
		return;

	job = kmalloc(sizeof(*job), GFP_ATOMIC);
	if (!job)
		return;
	job->uid = uid;
	INIT_WORK(&job->work, ap_replay);
	queue_work(ap_wq, &job->work);
}

/* The leader left top-app or the thread group is gone. */
void app_launch_abort(struct task_struct *leader)
{
	ap_learn_launch_abort(leader->tgid);
}

static ssize_t stats_show(struct kobject *kobj, struct kobj_attribute *attr,
			  char *buf)
{
	return sysfs_emit(buf,
			  "rec_sessions %ld\nrec_busy %ld\nrec_dropped %ld\n"
			  "replays %ld\nreplay_pages %ld\ndead_files %ld\nnokey %ld\n"
			  "stop_time %ld\nstop_mem %ld\nentries %u\n"
			  "launches_cold %ld\nlaunches_warm %ld\n"
			  "launch_end_settle %ld\nlaunch_end_cap %ld\n"
			  "launch_abort %ld\n",
			  atomic_long_read(&st_rec_sessions),
			  atomic_long_read(&st_rec_busy),
			  atomic_long_read(&st_rec_dropped),
			  atomic_long_read(&st_replays),
			  atomic_long_read(&st_replay_pages),
			  atomic_long_read(&st_dead_files),
			  atomic_long_read(&st_nokey),
			  atomic_long_read(&st_stop_time),
			  atomic_long_read(&st_stop_mem),
			  READ_ONCE(ap_nr_entries),
			  atomic_long_read(&st_launch[AP_ST_COLD]),
			  atomic_long_read(&st_launch[AP_ST_WARM]),
			  atomic_long_read(&st_launch[AP_ST_SETTLE]),
			  atomic_long_read(&st_launch[AP_ST_CAP]),
			  atomic_long_read(&st_launch[AP_ST_ABORT]));
}

static ssize_t entries_show(struct kobject *kobj, struct kobj_attribute *attr,
			    char *buf)
{
	struct ap_entry *e;
	int len = 0;

	mutex_lock(&ap_mutex);
	list_for_each_entry(e, &ap_lru, lru) {
		unsigned long pages = 0;
		u32 i;

		for (i = 0; i < e->nr_ranges; i++)
			pages += e->ranges[i].nr;
		len += sysfs_emit_at(buf, len,
				     "uid %u files %u ranges %u kb %lu launches %u\n",
				     e->uid, e->nr_files, e->nr_ranges,
				     pages << (PAGE_SHIFT - 10), e->launches);
	}
	mutex_unlock(&ap_mutex);
	return len;
}

static ssize_t reset_store(struct kobject *kobj, struct kobj_attribute *attr,
			   const char *buf, size_t count)
{
	mutex_lock(&ap_mutex);
	while (!list_empty(&ap_lru))
		ap_free_entry(list_first_entry(&ap_lru, struct ap_entry, lru));
	mutex_unlock(&ap_mutex);
	ap_learn_reset();
	return count;
}

static struct kobj_attribute stats_attr = __ATTR_RO(stats);
static struct kobj_attribute entries_attr = __ATTR_RO(entries);
static struct kobj_attribute reset_attr = __ATTR_WO(reset);

static struct attribute *ap_attrs[] = {
	&stats_attr.attr,
	&entries_attr.attr,
	&reset_attr.attr,
	NULL,
};

static const struct attribute_group ap_attr_group = {
	.attrs = ap_attrs,
};

static int __init app_prefetch_init(void)
{
	rec.files = kvmalloc_array(AP_REC_FILES, sizeof(*rec.files),
				   GFP_KERNEL);
	rec.ranges = kvmalloc_array(AP_MAX_RANGES, sizeof(*rec.ranges),
				    GFP_KERNEL);
	ap_wq = alloc_workqueue("app_prefetch", WQ_UNBOUND | WQ_FREEZABLE, 2);
	if (!rec.files || !rec.ranges || !ap_wq)
		return -ENOMEM;

	INIT_DELAYED_WORK(&rec_end_work, ap_rec_finish);

	ap_kobj = kobject_create_and_add("app_prefetch", mm_kobj);
	if (ap_kobj && sysfs_create_group(ap_kobj, &ap_attr_group))
		pr_warn("app_prefetch: sysfs registration failed\n");

	if (ap_learn_init(ap_kobj))
		pr_warn("app_prefetch: launch learning unavailable\n");

	WRITE_ONCE(ap_ready, true);
	return 0;
}
late_initcall(app_prefetch_init);
