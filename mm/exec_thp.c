// SPDX-License-Identifier: GPL-2.0
/*
 * Self-learning huge pages for hot executable file mappings.
 *
 * Large read-only executable mappings (system and apex libraries, odex and
 * oat files) are mapped with 4K pages and miss the small A55 TLBs. This
 * file lets khugepaged turn the hot 2M aligned ranges of such files into
 * huge page cache pages that are then mapped with a PMD, and nothing else:
 * anonymous THP stays under the global transparent_hugepage switch, which
 * may be "never".
 *
 * Which ranges are hot is learned from the accessed bits of the page
 * tables of every process that maps the file, sampled only while the
 * scan is allowed to run. The score of each 2M chunk is kept per file,
 * identified by (sb dev, inode number, generation, size), so a new
 * mapping of the same file in a new process does not start from zero.
 * Nothing is pinned: the table holds no inode reference and the huge
 * pages are ordinary clean page cache that reclaim frees as a whole.
 *
 * The scan is gated: it runs with the screen off, or on a charger, never
 * during an app launch or under memory pressure, with a small budget on
 * battery and a back-off while nothing changes.
 */

#define pr_fmt(fmt) KBUILD_MODNAME ": " fmt

#include <linux/atomic.h>
#include <linux/compat.h>
#include <linux/exec_thp.h>
#include <linux/fb.h>
#include <linux/fs.h>
#include <linux/hash.h>
#include <linux/huge_mm.h>
#include <linux/jiffies.h>
#include <linux/kdev_t.h>
#include <linux/khugepaged.h>
#include <linux/kobject.h>
#include <linux/list.h>
#include <linux/magic.h>
#include <linux/math64.h>
#include <linux/mm.h>
#include <linux/mman.h>
#include <linux/moduleparam.h>
#include <linux/overflow.h>
#include <linux/pagemap.h>
#include <linux/power_supply.h>
#include <linux/psi.h>
#include <linux/rcupdate.h>
#include <linux/sched.h>
#include <linux/sched/coredump.h>
#include <linux/sched/loadavg.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/sysfs.h>
#include <linux/vmstat.h>
#include "internal.h"

#define ET_MAX_FILES		128
#define ET_MAX_CHUNKS		256
#define ET_HASH_BITS		6
#define ET_SCORE_MAX		4
#define ET_FAIL_MAX		6
#define ET_BACKOFF_MAX		5
#define ET_CHG_POLL		(15 * HZ)
#define ET_SKIP_UNITS		16

#define ET_FS_EROFS		BIT(0)
#define ET_FS_EXT4		BIT(1)
#define ET_FS_F2FS		BIT(2)

enum et_gate {
	ET_GATE_OFF,
	ET_GATE_LAUNCH,
	ET_GATE_MEM,
	ET_GATE_ALLOC,
	ET_GATE_SCREEN_ON,
	ET_GATE_SETTLE,
	ET_GATE_BATT_SPENT,
	ET_GATE_OPEN_CHG_ON,
	ET_GATE_OPEN_CHG,
	ET_GATE_OPEN_IDLE,
	ET_GATE_MAX,
};

static const char * const et_gate_name[ET_GATE_MAX] = {
	[ET_GATE_OFF]		= "off",
	[ET_GATE_LAUNCH]	= "app_launch",
	[ET_GATE_MEM]		= "low_memory",
	[ET_GATE_ALLOC]		= "alloc_backoff",
	[ET_GATE_SCREEN_ON]	= "screen_on_battery",
	[ET_GATE_SETTLE]	= "screen_off_settle",
	[ET_GATE_BATT_SPENT]	= "battery_budget_spent",
	[ET_GATE_OPEN_CHG_ON]	= "charging_screen_on",
	[ET_GATE_OPEN_CHG]	= "charging_screen_off",
	[ET_GATE_OPEN_IDLE]	= "screen_off_battery",
};

struct et_chunk {
	unsigned long next_eval;
	unsigned long last_hot;
	u8 score;
	u8 fails;
	u8 collapsed;
};

struct et_file {
	struct hlist_node hnode;
	struct list_head lru;
	dev_t dev;
	unsigned long ino;
	u32 gen;
	u32 nr;
	loff_t size;
	struct et_chunk chunk[];
};

bool exec_thp_on __read_mostly = true;

static bool align_maps = true;
module_param(align_maps, bool, 0644);
MODULE_PARM_DESC(align_maps, "2M align large PROT_NONE anonymous reservations");

static bool compact = true;
module_param(compact, bool, 0644);
MODULE_PARM_DESC(compact, "allow direct compaction while charging with screen off");

static unsigned int fs_mask = ET_FS_EROFS | ET_FS_EXT4;
module_param(fs_mask, uint, 0644);
MODULE_PARM_DESC(fs_mask, "file systems: 1 erofs, 2 ext4, 4 f2fs");

static unsigned int hot_pct = 25;
module_param(hot_pct, uint, 0644);
MODULE_PARM_DESC(hot_pct, "percent of a chunk with young ptes that counts as hot");

static unsigned int score_min = 2;
module_param(score_min, uint, 0644);
MODULE_PARM_DESC(score_min, "hot observations needed before a chunk is collapsed");

static unsigned int eval_ms = 60000;
module_param(eval_ms, uint, 0644);
MODULE_PARM_DESC(eval_ms, "minimum time between two observations of a chunk");

static unsigned int decay_ms = 3600000;
module_param(decay_ms, uint, 0644);
MODULE_PARM_DESC(decay_ms, "time without a hot observation that costs one score");

static unsigned int max_none = 32;
module_param(max_none, uint, 0644);
MODULE_PARM_DESC(max_none, "absent pages per chunk that collapse may read in");

static unsigned int max_mb = 64;
module_param(max_mb, uint, 0644);
MODULE_PARM_DESC(max_mb, "limit for file huge pages in the system");

static unsigned int min_avail_kb = 393216;
module_param(min_avail_kb, uint, 0644);
MODULE_PARM_DESC(min_avail_kb, "do nothing below this available memory");

static unsigned int psi_max = 3;
module_param(psi_max, uint, 0644);
MODULE_PARM_DESC(psi_max, "do nothing above this memory some avg10 percent");

static unsigned int settle_ms = 30000;
module_param(settle_ms, uint, 0644);
MODULE_PARM_DESC(settle_ms, "wait this long after screen off on battery");

static unsigned int scan_pages = 16384;
module_param(scan_pages, uint, 0644);
MODULE_PARM_DESC(scan_pages, "scan budget per wakeup");

static unsigned int scan_pages_chg = 4096;
module_param(scan_pages_chg, uint, 0644);
MODULE_PARM_DESC(scan_pages_chg, "scan budget per wakeup while charging with screen on");

static unsigned int open_ms = 10000;
module_param(open_ms, uint, 0644);
MODULE_PARM_DESC(open_ms, "sleep between scans while allowed");

static unsigned int closed_ms = 60000;
module_param(closed_ms, uint, 0644);
MODULE_PARM_DESC(closed_ms, "sleep between checks while not allowed");

static unsigned int batt_pages = 131072;
module_param(batt_pages, uint, 0644);
MODULE_PARM_DESC(batt_pages, "scan budget per screen off period on battery");

static unsigned int batt_chunks = 8;
module_param(batt_chunks, uint, 0644);
MODULE_PARM_DESC(batt_chunks, "collapses per screen off period on battery");

static unsigned int alloc_retry_ms = 300000;
module_param(alloc_retry_ms, uint, 0644);
MODULE_PARM_DESC(alloc_retry_ms, "pause after a failed huge page allocation");

static DEFINE_SPINLOCK(et_lock);
static struct hlist_head et_hash[1 << ET_HASH_BITS];
static LIST_HEAD(et_lru);
static unsigned int et_nr_files;

static bool et_screen_on = true;
static unsigned long et_off_at;
static bool et_pass_idle;
static bool et_pass_charging;
static unsigned int et_pass_budget;
static bool et_chg;
static unsigned long et_chg_stamp;
static unsigned long et_alloc_fail_until;
static enum et_gate et_gate_now = ET_GATE_SCREEN_ON;
static unsigned int et_backoff;
static int et_act_seen;
static atomic_t et_activity = ATOMIC_INIT(0);
static atomic_t et_batt_units = ATOMIC_INIT(0);
static atomic_t et_batt_chunks = ATOMIC_INIT(0);

static atomic_long_t st_gate[ET_GATE_MAX];
static atomic_long_t st_passes;
static atomic_long_t st_units;
static atomic_long_t st_run_ns;
static atomic_long_t st_evals;
static atomic_long_t st_hot;
static atomic_long_t st_attempts;
static atomic_long_t st_collapsed;
static atomic_long_t st_failed;
static atomic_long_t st_alloc_fail;
static atomic_long_t st_cap;
static atomic_long_t st_aligned;

static inline unsigned int et_hashfn(dev_t dev, unsigned long ino)
{
	return hash_long(ino + dev, ET_HASH_BITS);
}

static bool et_fs_ok(struct inode *inode)
{
	unsigned int bit;

	switch (inode->i_sb->s_magic) {
	case EROFS_SUPER_MAGIC_V1:
		bit = ET_FS_EROFS;
		break;
	case EXT4_SUPER_MAGIC:
		bit = ET_FS_EXT4;
		break;
	case F2FS_SUPER_MAGIC:
		bit = ET_FS_F2FS;
		break;
	default:
		return false;
	}
	return READ_ONCE(fs_mask) & bit;
}

bool exec_thp_vma_ok(struct vm_area_struct *vma, unsigned long vm_flags)
{
	struct inode *inode;

	if (!exec_thp_enabled() || !vma->vm_file)
		return false;
	if (!(vm_flags & VM_EXEC) ||
	    (vm_flags & (VM_WRITE | VM_LOCKED | VM_NO_KHUGEPAGED)))
		return false;
	if (!transhuge_vma_enabled(vma, vm_flags))
		return false;
	if (!IS_ALIGNED((vma->vm_start >> PAGE_SHIFT) - vma->vm_pgoff,
			HPAGE_PMD_NR))
		return false;

	inode = file_inode(vma->vm_file);
	if (!S_ISREG(inode->i_mode) || inode_is_open_for_write(inode))
		return false;
	return et_fs_ok(inode);
}

/* et_lock held */
static void et_drop(struct et_file *f)
{
	hlist_del(&f->hnode);
	list_del(&f->lru);
	et_nr_files--;
	kfree(f);
}

/* et_lock held; a file whose size changed is a different file */
static struct et_file *et_find(struct inode *inode)
{
	dev_t dev = inode->i_sb->s_dev;
	struct et_file *f;

	hlist_for_each_entry(f, &et_hash[et_hashfn(dev, inode->i_ino)], hnode) {
		if (f->ino != inode->i_ino || f->dev != dev ||
		    f->gen != inode->i_generation)
			continue;
		if (f->size != i_size_read(inode)) {
			et_drop(f);
			return NULL;
		}
		return f;
	}
	return NULL;
}

static void et_add(struct inode *inode)
{
	loff_t size = i_size_read(inode);
	struct et_file *f, *old;
	u32 nr = min_t(loff_t, DIV_ROUND_UP(size, HPAGE_PMD_SIZE),
		       ET_MAX_CHUNKS);

	if (!nr)
		return;
	f = kzalloc(struct_size(f, chunk, nr), GFP_KERNEL);
	if (!f)
		return;
	f->dev = inode->i_sb->s_dev;
	f->ino = inode->i_ino;
	f->gen = inode->i_generation;
	f->size = size;
	f->nr = nr;

	spin_lock(&et_lock);
	old = et_find(inode);
	if (old) {
		list_move(&old->lru, &et_lru);
		spin_unlock(&et_lock);
		kfree(f);
		return;
	}
	if (et_nr_files >= ET_MAX_FILES)
		et_drop(list_last_entry(&et_lru, struct et_file, lru));
	hlist_add_head(&f->hnode, &et_hash[et_hashfn(f->dev, f->ino)]);
	list_add(&f->lru, &et_lru);
	et_nr_files++;
	spin_unlock(&et_lock);
	atomic_inc(&et_activity);
}

void exec_thp_vma_mapped(struct vm_area_struct *vma)
{
	struct mm_struct *mm = vma->vm_mm;
	unsigned long hstart, hend;

	if (!exec_thp_vma_ok(vma, vma->vm_flags))
		return;
	hstart = (vma->vm_start + ~HPAGE_PMD_MASK) & HPAGE_PMD_MASK;
	hend = vma->vm_end & HPAGE_PMD_MASK;
	if (hstart >= hend)
		return;

	atomic_long_inc(&st_aligned);
	et_add(file_inode(vma->vm_file));
	if (!test_bit(MMF_VM_HUGEPAGE, &mm->flags) &&
	    !test_bit(MMF_DISABLE_THP, &mm->flags))
		__khugepaged_enter(mm);
}

/*
 * The linker reserves the address range of a library with one PROT_NONE
 * anonymous mapping and then maps the segments over it, so a 2M aligned
 * reservation is what makes the text of a large library eligible.
 */
unsigned long exec_thp_align_area(struct file *file, unsigned long addr,
				  unsigned long len, unsigned long prot,
				  unsigned long flags)
{
	unsigned long hint;

	if (file || addr || prot != PROT_NONE || len < HPAGE_PMD_SIZE ||
	    is_compat_task())
		return addr;
	if (!exec_thp_enabled() || !READ_ONCE(align_maps))
		return addr;
	if ((flags & MAP_TYPE) != MAP_PRIVATE ||
	    (flags & (MAP_FIXED | MAP_HUGETLB | MAP_GROWSDOWN | MAP_STACK)))
		return addr;
	if (len > TASK_SIZE - HPAGE_PMD_SIZE)
		return addr;

	hint = get_unmapped_area(NULL, 0, len + HPAGE_PMD_SIZE, 0, flags);
	if (IS_ERR_VALUE(hint))
		return addr;
	return ALIGN(hint, HPAGE_PMD_SIZE);
}

static unsigned int et_walk(struct mm_struct *mm, unsigned long haddr)
{
	unsigned int young = 0, i;
	spinlock_t *ptl;
	pte_t *pte, *p;
	pmd_t *pmd;

	pmd = mm_find_pmd(mm, haddr);
	if (!pmd || pmd_trans_unstable(pmd))
		return 0;

	pte = pte_offset_map_lock(mm, pmd, haddr, &ptl);
	for (i = 0, p = pte; i < HPAGE_PMD_NR; i++, p++) {
		pte_t e = READ_ONCE(*p);

		if (pte_present(e) && pte_young(e))
			young++;
	}
	pte_unmap_unlock(pte, ptl);
	return young;
}

static bool et_chunk_is_thp(struct inode *inode, pgoff_t pgoff)
{
	struct page *page;
	bool thp;

	rcu_read_lock();
	page = xa_load(&inode->i_mapping->i_pages, pgoff);
	thp = page && !xa_is_value(page) && PageTransCompound(page);
	rcu_read_unlock();
	return thp;
}

static unsigned long et_eval_jiffies(void)
{
	return msecs_to_jiffies(READ_ONCE(eval_ms));
}

/* Called from the khugepaged scan with mmap_lock held for read. */
bool exec_thp_chunk_wanted(struct vm_area_struct *vma, unsigned long haddr,
			   unsigned int *max_none_out)
{
	struct inode *inode = file_inode(vma->vm_file);
	pgoff_t pgoff = linear_page_index(vma, haddr);
	pgoff_t idx = pgoff >> HPAGE_PMD_ORDER;
	unsigned long now = jiffies;
	unsigned int young, thr;
	struct et_chunk *c;
	struct et_file *f;
	bool want = false, known, inrange = false;

	spin_lock(&et_lock);
	f = et_find(inode);
	known = f;
	if (f && idx < f->nr) {
		inrange = true;
		if (time_before(now, f->chunk[idx].next_eval)) {
			spin_unlock(&et_lock);
			return false;
		}
	}
	spin_unlock(&et_lock);
	if (!known) {
		et_add(inode);
		return false;
	}
	if (!inrange)
		return false;

	young = et_walk(vma->vm_mm, haddr);
	atomic_long_inc(&st_evals);
	thr = READ_ONCE(hot_pct) * HPAGE_PMD_NR / 100;

	spin_lock(&et_lock);
	f = et_find(inode);
	if (!f || idx >= f->nr)
		goto out;
	c = &f->chunk[idx];
	if (time_before(now, c->next_eval))
		goto out;

	c->next_eval = now + (et_eval_jiffies() <<
			      min_t(u8, c->fails, ET_FAIL_MAX));
	if (young && young >= thr) {
		atomic_long_inc(&st_hot);
		if (c->score < ET_SCORE_MAX) {
			c->score++;
			atomic_inc(&et_activity);
		}
		c->last_hot = now;
	} else if (c->score &&
		   time_after(now, c->last_hot +
				   msecs_to_jiffies(READ_ONCE(decay_ms)))) {
		c->score--;
		c->last_hot = now;
	}

	if (c->score < READ_ONCE(score_min))
		goto out;

	if (et_chunk_is_thp(inode, pgoff)) {
		c->collapsed = 1;
		c->next_eval = now + (et_eval_jiffies() << 3);
		goto out;
	}
	c->collapsed = 0;

	if (global_node_page_state(NR_FILE_THPS) >=
	    READ_ONCE(max_mb) / (HPAGE_PMD_SIZE >> 20)) {
		atomic_long_inc(&st_cap);
		goto out;
	}
	if (!READ_ONCE(et_pass_charging) &&
	    atomic_dec_if_positive(&et_batt_chunks) < 0)
		goto out;

	atomic_long_inc(&st_attempts);
	atomic_inc(&et_activity);
	*max_none_out = min_t(unsigned int, READ_ONCE(max_none),
			      HPAGE_PMD_NR - 1);
	want = true;
out:
	spin_unlock(&et_lock);
	return want;
}

void exec_thp_chunk_done(struct file *file, unsigned long pgoff, bool collapsed)
{
	struct inode *inode = file_inode(file);
	pgoff_t idx = pgoff >> HPAGE_PMD_ORDER;
	unsigned long now = jiffies;
	struct et_chunk *c;
	struct et_file *f;

	spin_lock(&et_lock);
	f = et_find(inode);
	if (!f || idx >= f->nr)
		goto out;
	c = &f->chunk[idx];
	if (collapsed) {
		c->collapsed = 1;
		c->fails = 0;
		c->next_eval = now + (et_eval_jiffies() << 3);
	} else {
		if (c->fails < ET_FAIL_MAX)
			c->fails++;
		c->next_eval = now + (et_eval_jiffies() << c->fails);
	}
out:
	spin_unlock(&et_lock);
	atomic_long_inc(collapsed ? &st_collapsed : &st_failed);
}

static bool et_charging(void)
{
	if (!et_chg_stamp || time_after(jiffies, et_chg_stamp + ET_CHG_POLL)) {
		et_chg = power_supply_is_system_supplied() > 0;
		et_chg_stamp = jiffies | 1;
	}
	return et_chg;
}

static bool et_low_mem(void)
{
	if ((unsigned long)si_mem_available() <
	    ((unsigned long)READ_ONCE(min_avail_kb) >> (PAGE_SHIFT - 10)))
		return true;
#ifdef CONFIG_PSI
	if (!static_branch_likely(&psi_disabled) &&
	    READ_ONCE(psi_system.avg[PSI_MEM_SOME][0]) >=
	    (unsigned long)READ_ONCE(psi_max) * FIXED_1)
		return true;
#endif
	return false;
}

static enum et_gate et_gate_eval(bool *charging)
{
	*charging = false;
	if (!exec_thp_enabled())
		return ET_GATE_OFF;
	if (READ_ONCE(am_app_launch))
		return ET_GATE_LAUNCH;
	if (et_low_mem())
		return ET_GATE_MEM;
	if (time_before(jiffies, READ_ONCE(et_alloc_fail_until)))
		return ET_GATE_ALLOC;

	*charging = et_charging();
	if (READ_ONCE(et_screen_on))
		return *charging ? ET_GATE_OPEN_CHG_ON : ET_GATE_SCREEN_ON;
	if (*charging)
		return ET_GATE_OPEN_CHG;
	if (time_before(jiffies, READ_ONCE(et_off_at) +
				 msecs_to_jiffies(READ_ONCE(settle_ms))))
		return ET_GATE_SETTLE;
	return ET_GATE_OPEN_IDLE;
}

unsigned int exec_thp_scan_budget(void)
{
	unsigned int budget = READ_ONCE(scan_pages);
	bool charging;
	enum et_gate g = et_gate_eval(&charging);
	int left;

	if (g == ET_GATE_OPEN_IDLE) {
		left = atomic_read(&et_batt_units);
		if (left <= 0)
			g = ET_GATE_BATT_SPENT;
		else
			budget = min_t(unsigned int, budget, left);
	} else if (g == ET_GATE_OPEN_CHG_ON) {
		budget = min(budget, READ_ONCE(scan_pages_chg));
	}

	WRITE_ONCE(et_gate_now, g);
	atomic_long_inc(&st_gate[g]);
	if (g < ET_GATE_OPEN_CHG_ON)
		return 0;

	WRITE_ONCE(et_pass_charging, charging);
	WRITE_ONCE(et_pass_idle, !charging);
	WRITE_ONCE(et_pass_budget, budget);
	if (!charging)
		atomic_sub(budget, &et_batt_units);
	return budget;
}

bool exec_thp_should_abort(void)
{
	if (!exec_thp_enabled() || READ_ONCE(am_app_launch))
		return true;
	return READ_ONCE(et_pass_idle) && READ_ONCE(et_screen_on);
}

void exec_thp_pass_done(unsigned int progress, u64 runtime_ns)
{
	int act = atomic_read(&et_activity);
	unsigned int budget = READ_ONCE(et_pass_budget);

	if (READ_ONCE(et_pass_idle) && progress < budget)
		atomic_add(budget - progress, &et_batt_units);

	if (act != et_act_seen) {
		et_act_seen = act;
		et_backoff = 0;
	} else if (et_backoff < ET_BACKOFF_MAX) {
		et_backoff++;
	}

	atomic_long_inc(&st_passes);
	atomic_long_add(progress, &st_units);
	atomic_long_add(runtime_ns, &st_run_ns);
}

unsigned int exec_thp_sleep_ms(void)
{
	if (READ_ONCE(et_gate_now) < ET_GATE_OPEN_CHG_ON)
		return READ_ONCE(closed_ms);
	return READ_ONCE(open_ms) << et_backoff;
}

gfp_t exec_thp_gfp(void)
{
	gfp_t gfp = GFP_TRANSHUGE_LIGHT;

	if (READ_ONCE(compact) && READ_ONCE(et_pass_charging) &&
	    !READ_ONCE(et_screen_on))
		gfp |= __GFP_DIRECT_RECLAIM | __GFP_NORETRY;
	return gfp;
}

void exec_thp_alloc_failed(void)
{
	atomic_long_inc(&st_alloc_fail);
	WRITE_ONCE(et_alloc_fail_until, jiffies +
		   msecs_to_jiffies(READ_ONCE(alloc_retry_ms)));
}

/*
 * Called from fb_blank() of fb0. The fb notifier chain lives in the fb
 * module, which a built-in cannot register on, so fb_blank() reports here.
 */
void exec_thp_screen(int blank, bool early)
{
	if (blank == FB_BLANK_UNBLANK) {
		WRITE_ONCE(et_screen_on, true);
	} else if (!early) {
		WRITE_ONCE(et_off_at, jiffies);
		atomic_set(&et_batt_units, READ_ONCE(batt_pages));
		atomic_set(&et_batt_chunks, READ_ONCE(batt_chunks));
		WRITE_ONCE(et_screen_on, false);
	}
}
EXPORT_SYMBOL_GPL(exec_thp_screen);

static int et_enable_set(const char *val, const struct kernel_param *kp)
{
	int ret = param_set_bool(val, kp);

	if (!ret)
		start_stop_khugepaged();
	return ret;
}

static const struct kernel_param_ops et_enable_ops = {
	.set = et_enable_set,
	.get = param_get_bool,
};
module_param_cb(enable, &et_enable_ops, &exec_thp_on, 0644);
MODULE_PARM_DESC(enable, "learn hot executable ranges and back them with huge pages");

static ssize_t stats_show(struct kobject *kobj, struct kobj_attribute *attr,
			  char *buf)
{
	unsigned int files = 0, learned_files = 0, learned = 0, collapsed = 0;
	struct et_file *f;
	int len = 0, i;
	u32 j;

	spin_lock(&et_lock);
	list_for_each_entry(f, &et_lru, lru) {
		unsigned int l = 0;

		files++;
		for (j = 0; j < f->nr; j++) {
			if (f->chunk[j].score >= READ_ONCE(score_min))
				l++;
			if (f->chunk[j].collapsed)
				collapsed++;
		}
		learned += l;
		if (l)
			learned_files++;
	}
	spin_unlock(&et_lock);

	len += sysfs_emit_at(buf, len,
			     "enabled %d\ngate %s\nscreen_on %d\ncharging %d\n"
			     "files %u\nlearned_files %u\nlearned_chunks %u\n"
			     "collapsed_chunks %u\nfile_thp_now %lu\n"
			     "mapped_aligned_vmas %ld\npasses %ld\nscan_units %ld\n"
			     "work_ms %llu\nevals %ld\nhot_obs %ld\n"
			     "attempts %ld\ncollapsed %ld\nfailed %ld\n"
			     "alloc_fail %ld\ncap_hit %ld\nbackoff %u\n",
			     exec_thp_enabled(), et_gate_name[et_gate_now],
			     READ_ONCE(et_screen_on), et_chg, files,
			     learned_files, learned, collapsed,
			     global_node_page_state(NR_FILE_THPS),
			     atomic_long_read(&st_aligned),
			     atomic_long_read(&st_passes),
			     atomic_long_read(&st_units),
			     div_u64(atomic_long_read(&st_run_ns),
				     NSEC_PER_MSEC),
			     atomic_long_read(&st_evals),
			     atomic_long_read(&st_hot),
			     atomic_long_read(&st_attempts),
			     atomic_long_read(&st_collapsed),
			     atomic_long_read(&st_failed),
			     atomic_long_read(&st_alloc_fail),
			     atomic_long_read(&st_cap), et_backoff);
	for (i = 0; i < ET_GATE_MAX; i++)
		len += sysfs_emit_at(buf, len, "gate_%s %ld\n", et_gate_name[i],
				     atomic_long_read(&st_gate[i]));
	return len;
}

static ssize_t entries_show(struct kobject *kobj, struct kobj_attribute *attr,
			    char *buf)
{
	struct et_file *f;
	int len = 0;

	spin_lock(&et_lock);
	list_for_each_entry(f, &et_lru, lru) {
		unsigned int hot = 0, done = 0;
		u32 j;

		if (len > PAGE_SIZE - 128)
			break;
		for (j = 0; j < f->nr; j++) {
			if (f->chunk[j].score >= READ_ONCE(score_min))
				hot++;
			if (f->chunk[j].collapsed)
				done++;
		}
		len += sysfs_emit_at(buf, len,
				     "dev %u:%u ino %lu gen %u mb %llu chunks %u hot %u thp %u\n",
				     MAJOR(f->dev), MINOR(f->dev), f->ino,
				     f->gen, (unsigned long long)f->size >> 20,
				     f->nr, hot, done);
	}
	spin_unlock(&et_lock);
	return len;
}

static ssize_t reset_store(struct kobject *kobj, struct kobj_attribute *attr,
			   const char *buf, size_t count)
{
	spin_lock(&et_lock);
	while (!list_empty(&et_lru))
		et_drop(list_first_entry(&et_lru, struct et_file, lru));
	spin_unlock(&et_lock);
	return count;
}

static struct kobj_attribute stats_attr = __ATTR_RO(stats);
static struct kobj_attribute entries_attr = __ATTR_RO(entries);
static struct kobj_attribute reset_attr = __ATTR_WO(reset);

static struct attribute *et_attrs[] = {
	&stats_attr.attr,
	&entries_attr.attr,
	&reset_attr.attr,
	NULL,
};

static const struct attribute_group et_attr_group = {
	.attrs = et_attrs,
};

static int __init exec_thp_init(void)
{
	struct kobject *kobj;

	kobj = kobject_create_and_add("exec_thp", mm_kobj);
	if (kobj && sysfs_create_group(kobj, &et_attr_group))
		pr_warn("sysfs registration failed\n");

	start_stop_khugepaged();
	return 0;
}
late_initcall(exec_thp_init);
