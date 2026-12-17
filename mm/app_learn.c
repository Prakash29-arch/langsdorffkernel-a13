// SPDX-License-Identifier: GPL-2.0
/*
 * Per-uid learned launch boost and prefetch budget.
 *
 * The power HAL announces a launch by setting am_app_launch for a fixed
 * window. The kernel owns the CPU frequency floor for that window: it
 * starts at the legacy level (2002 MHz until the window closes) and,
 * once zygote specialises the launching uid, moves to the level that
 * uid has been measured to need.
 *
 * Every launch of a uid is sampled once (CPU time and major faults of
 * the process over sample_ms). The samples feed an exponential moving
 * average that moves the uid's level one step per launch. CPU-bound
 * launches step up, launches that are mostly waiting step down.
 *
 * Energy never rises above the legacy boost on average. The level above
 * the legacy one (extra hold after the window) is paid for out of a
 * credit that only grows when a launch used less than the legacy boost.
 *
 * The same samples move the per-uid readahead budget used by
 * app_prefetch: down when the app barely faults, up only when the last
 * replay hit its budget and the app still faults a lot.
 *
 * The GPU follows the same shape. The launch window carries a GPU floor
 * that starts at the legacy 754 MHz and drops to the level of the uid
 * once it is known. While the app runs, mali_kbase reports one session
 * per stretch of frames (peak demand in MHz, share of frames that were
 * late or wanted more than the level allows). A uid starts at the top
 * level, with the top clock as the seed, and has to prove every step
 * down: one level per session whose late and capped shares are low.
 * Late or capped frames move it one level up at once and hold it there
 * for a few sessions. The level bounds the floor the frame predictor in
 * mali_kbase may ask for. The energy of the GPU floor is accounted in
 * mali_kbase, which owns the credit, the high start included.
 */

#include <linux/atomic.h>
#include <linux/jiffies.h>
#include <linux/kobject.h>
#include <linux/math64.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/notifier.h>
#include <linux/pid.h>
#include <linux/sched.h>
#include <linux/sched/cputime.h>
#include <linux/sched/signal.h>
#include <linux/sched/task.h>
#include <linux/slab.h>
#include <linux/sysfs.h>
#include <linux/workqueue.h>
#include <linux/app_learn_gpu.h>
#include <soc/samsung/exynos-ufcc.h>
#include "app_learn.h"

struct ap_lv {
	unsigned int khz;
	unsigned int cap_ms;	/* release this long after begin, 0: window */
	unsigned int ext_ms;	/* keep this long after the window closes */
};

static const struct ap_lv ap_lv[AP_LEARN_LV_MAX + 1] = {
	{ 0,       0,    0 },
	{ 1456000, 1500, 0 },
	{ 1742000, 2000, 0 },
	{ 2002000, 0,    0 },
	{ 2002000, 0,    1500 },
};

struct ap_glv {
	unsigned int launch_khz;
	unsigned int hold_ms;
	unsigned int cap_khz;
};

static const struct ap_glv ap_glv[AP_LEARN_GLV_MAX + 1] = {
	{ 0,      0,    598000  },
	{ 433000, 1000, 754000  },
	{ 598000, 1500, 865000  },
	{ 754000, 1500, 1001000 },
	{ 754000, 1500, 1196000 },
};

struct ap_look {
	unsigned int level;
	unsigned int glevel;
};

struct ap_ident {
	struct work_struct work;
	uid_t uid;
	struct pid *pid;
};

struct ap_fb {
	unsigned int cpu_pm;
	unsigned int majflt;
};

struct ap_cost {
	u64 cost;
	u64 base;
};

struct ap_rp {
	unsigned long pages;
	bool hit;
};

static bool enable = true;
module_param(enable, bool, 0644);
MODULE_PARM_DESC(enable, "kernel owns the CPU floor of the launch boost");

static bool learn = true;
module_param(learn, bool, 0644);
MODULE_PARM_DESC(learn, "adapt the launch level and prefetch budget per uid");

static unsigned int min_level = 1;
module_param(min_level, uint, 0644);
MODULE_PARM_DESC(min_level, "lowest launch level a uid can be demoted to");

static unsigned int need_hi_pm = 1000;
module_param(need_hi_pm, uint, 0644);
MODULE_PARM_DESC(need_hi_pm, "CPU permille of one cpu that asks for the top level");

static unsigned int need_lo_pm = 400;
module_param(need_lo_pm, uint, 0644);
MODULE_PARM_DESC(need_lo_pm, "CPU permille of one cpu below which the level drops");

static unsigned int mf_hi = 500;
module_param(mf_hi, uint, 0644);
MODULE_PARM_DESC(mf_hi, "major faults per launch that raise the prefetch budget");

static unsigned int mf_lo = 100;
module_param(mf_lo, uint, 0644);
MODULE_PARM_DESC(mf_lo, "major faults per launch below which the budget drops");

static unsigned int learn_samples = 2;
module_param(learn_samples, uint, 0644);
MODULE_PARM_DESC(learn_samples, "samples before a uid level may change");

static unsigned int sample_ms = 3000;
module_param(sample_ms, uint, 0644);
MODULE_PARM_DESC(sample_ms, "sampling window after the uid is identified");

static unsigned int failsafe_ms = 6000;
module_param(failsafe_ms, uint, 0644);
MODULE_PARM_DESC(failsafe_ms, "release the floor if the window never closes");

static bool gpu_learn = true;
module_param(gpu_learn, bool, 0644);
MODULE_PARM_DESC(gpu_learn, "own the GPU floor of the launch window and learn a GPU level per uid");

static unsigned int gpu_press_hi = 100;
module_param(gpu_press_hi, uint, 0644);
MODULE_PARM_DESC(gpu_press_hi, "permille of capped frames that raise the GPU level");

static unsigned int gpu_late_hi = 100;
module_param(gpu_late_hi, uint, 0644);
MODULE_PARM_DESC(gpu_late_hi, "permille of late frames that raise the GPU level");

static unsigned int gpu_late_lo = 20;
module_param(gpu_late_lo, uint, 0644);
MODULE_PARM_DESC(gpu_late_lo, "permille of late and capped frames below which the GPU level drops");

static unsigned int gpu_hold = 3;
module_param(gpu_hold, uint, 0644);
MODULE_PARM_DESC(gpu_hold, "sessions the GPU level stays after it was raised");

static struct {
	struct mutex lock;
	bool started;
	bool finished;
	bool settled;
	unsigned long t_begin;
	unsigned long t_finish;
	unsigned long t_apply;
	unsigned int khz;
	unsigned int level;
	u64 cost;
	s64 credit;
	uid_t uid;
	struct pid *pid;
	u64 cpu0;
	unsigned long mf0;
	unsigned long t_ident;
	unsigned int gkhz;
	unsigned int glevel;
} S = {
	.lock = __MUTEX_INITIALIZER(S.lock),
};

static struct workqueue_struct *ap_wq;
static struct work_struct begin_work;
static struct work_struct finish_work;
static struct delayed_work rel_work;
static struct delayed_work sample_work;
static struct delayed_work grel_work;
static bool ap_ok;

static atomic_long_t st_begins;
static atomic_long_t st_finishes;
static atomic_long_t st_idents;
static atomic_long_t st_samples;
static atomic_long_t st_deny_credit;
static atomic_long_t st_ufc_fail;
static atomic64_t st_cost;
static atomic64_t st_base;
static atomic_long_t st_lv[AP_LEARN_LV_MAX + 1];
static atomic_long_t st_glv[AP_LEARN_GLV_MAX + 1];
static atomic_long_t st_gsessions;
static atomic_long_t st_gfirst;
static atomic_long_t st_ghints;
static atomic_long_t st_gset;
static atomic_long_t st_gfail;

static u64 ap_w(unsigned int khz)
{
	return (u64)(khz / 1000) * (khz / 1000) / 1000;
}

static u64 ap_ext_cost(void)
{
	const struct ap_lv *lv = &ap_lv[AP_LEARN_LV_MAX];

	return (u64)lv->ext_ms * ap_w(lv->khz);
}

static bool ap_ufc_set(int khz)
{
	int (*fn)(enum ufc_user_type, enum ufc_ctrl_type, int);
	int ret;

	fn = symbol_get(ufc_update_request);
	if (!fn)
		return false;
	ret = fn(ARGOS, PM_QOS_MIN_LIMIT, khz);
	symbol_put(ufc_update_request);
	return !ret;
}

static bool ap_gpu_floor(unsigned int khz, bool begin)
{
	void (*fn)(unsigned int, bool);

	fn = symbol_get(gpex_pred_launch_floor);
	if (!fn)
		return false;
	fn(khz, begin);
	symbol_put(gpex_pred_launch_floor);
	return true;
}

/* S.lock held */
static void ap_gpu_set(unsigned int khz, bool begin)
{
	if (khz == S.gkhz && !begin)
		return;

	if (!ap_gpu_floor(khz, begin)) {
		atomic_long_inc(&st_gfail);
		return;
	}
	atomic_long_inc(&st_gset);
	S.gkhz = khz;
}

/* S.lock held */
static void ap_gresched(void)
{
	unsigned long now = jiffies, due, limit;

	if (!S.gkhz)
		return;

	due = S.t_begin + msecs_to_jiffies(ap_glv[S.glevel].hold_ms);
	limit = S.t_begin + msecs_to_jiffies(READ_ONCE(failsafe_ms));
	if (time_after(due, limit))
		due = limit;

	if (time_before_eq(due, now))
		ap_gpu_set(0, false);
	else
		mod_delayed_work(ap_wq, &grel_work, due - now);
}

static void ap_accrue(unsigned long now)
{
	if (S.khz)
		S.cost += (u64)jiffies_to_msecs(now - S.t_apply) *
			  ap_w(S.khz);
	S.t_apply = now;
}

/* S.lock held */
static void ap_set_floor(unsigned int khz)
{
	ap_accrue(jiffies);
	if (khz == S.khz)
		return;

	if (!khz) {
		if (!ap_ufc_set(-1))
			atomic_long_inc(&st_ufc_fail);
		S.khz = 0;
		return;
	}
	if (!ap_ufc_set(khz)) {
		atomic_long_inc(&st_ufc_fail);
		return;
	}
	S.khz = khz;
}

static void ap_cost_op(struct ap_learn *l, void *arg)
{
	const struct ap_cost *c = arg;

	l->cost += c->cost;
	l->base += c->base;
}

/* S.lock held */
static void ap_settle(void)
{
	u64 base, max;
	s64 credit;

	if (S.settled || !S.started || !S.finished || S.khz)
		return;

	S.settled = true;
	base = (u64)jiffies_to_msecs(S.t_finish - S.t_begin) *
	       ap_w(ap_lv[AP_LEARN_LV_DEF].khz);
	max = ap_ext_cost() * 8;

	credit = S.credit + (s64)base - (s64)S.cost;
	S.credit = clamp_t(s64, credit, 0, max);

	atomic64_add(S.cost, &st_cost);
	atomic64_add(base, &st_base);

	if (S.uid) {
		struct ap_cost c = { S.cost, base };

		ap_learn_entry_op(S.uid, false, ap_cost_op, &c);
	}
}

/* S.lock held */
static void ap_release(void)
{
	ap_set_floor(0);
	ap_gpu_set(0, false);
	ap_settle();
}

/* S.lock held */
static void ap_resched(void)
{
	const struct ap_lv *lv = &ap_lv[S.level];
	unsigned long now = jiffies, due;

	if (!S.khz)
		return;

	if (S.finished)
		due = S.t_finish + msecs_to_jiffies(lv->ext_ms);
	else
		due = S.t_begin + msecs_to_jiffies(READ_ONCE(failsafe_ms));

	if (lv->cap_ms) {
		unsigned long cap = S.t_begin + msecs_to_jiffies(lv->cap_ms);

		if (time_before(cap, due))
			due = cap;
	}

	if (time_before_eq(due, now))
		ap_release();
	else
		mod_delayed_work(ap_wq, &rel_work, due - now);
}

/* S.lock held */
static void ap_drop_pid(void)
{
	put_pid(S.pid);
	S.pid = NULL;
}

static void ap_task_stats(struct task_struct *p, u64 *cpu_ns,
			  unsigned long *majflt)
{
	struct task_cputime tc;
	struct task_struct *t;
	unsigned long flags, mf = 0;

	thread_group_cputime(p, &tc);
	*cpu_ns = tc.sum_exec_runtime;

	if (lock_task_sighand(p, &flags)) {
		mf = p->signal->maj_flt;
		for_each_thread(p, t)
			mf += t->maj_flt;
		unlock_task_sighand(p, &flags);
	}
	*majflt = mf;
}

static void ap_begin_fn(struct work_struct *work)
{
	mutex_lock(&S.lock);
	if (S.started && !S.settled) {
		if (!S.finished) {
			S.finished = true;
			S.t_finish = jiffies;
		}
		ap_release();
	}
	cancel_delayed_work(&rel_work);
	cancel_delayed_work(&sample_work);
	cancel_delayed_work(&grel_work);
	ap_drop_pid();

	S.started = true;
	S.finished = false;
	S.settled = false;
	S.cost = 0;
	S.uid = 0;
	S.level = AP_LEARN_LV_DEF;
	S.t_begin = jiffies;
	S.t_apply = S.t_begin;

	atomic_long_inc(&st_begins);
	atomic_long_inc(&st_lv[AP_LEARN_LV_DEF]);
	ap_set_floor(ap_lv[AP_LEARN_LV_DEF].khz);
	ap_resched();

	if (READ_ONCE(gpu_learn)) {
		S.glevel = AP_LEARN_GLV_DEF;
		atomic_long_inc(&st_glv[AP_LEARN_GLV_DEF]);
		ap_gpu_set(ap_glv[AP_LEARN_GLV_DEF].launch_khz, true);
		ap_gresched();
	}
	mutex_unlock(&S.lock);
}

static void ap_finish_fn(struct work_struct *work)
{
	mutex_lock(&S.lock);
	if (S.started && !S.finished) {
		S.finished = true;
		S.t_finish = jiffies;
		atomic_long_inc(&st_finishes);
		ap_gpu_set(0, false);
		if (S.khz)
			ap_resched();
		else
			ap_settle();
	}
	mutex_unlock(&S.lock);
}

static void ap_rel_fn(struct work_struct *work)
{
	mutex_lock(&S.lock);
	if (S.started && S.khz) {
		unsigned long limit = S.t_begin +
				      msecs_to_jiffies(READ_ONCE(failsafe_ms));

		if (!S.finished && time_after_eq(jiffies, limit)) {
			S.finished = true;
			S.t_finish = jiffies;
		}
		ap_release();
	}
	mutex_unlock(&S.lock);
}

static void ap_grel_fn(struct work_struct *work)
{
	mutex_lock(&S.lock);
	ap_gpu_set(0, false);
	mutex_unlock(&S.lock);
}

static void ap_look_op(struct ap_learn *l, void *arg)
{
	struct ap_look *lk = arg;

	lk->level = l->level;
	lk->glevel = l->g_level;
}

static void ap_ident_fn(struct work_struct *work)
{
	struct ap_ident *id = container_of(work, struct ap_ident, work);
	struct task_struct *p;
	struct ap_look lk = { AP_LEARN_LV_DEF, AP_LEARN_GLV_DEF };
	unsigned int want, gwant;
	unsigned int lo;

	mutex_lock(&S.lock);
	if (!S.started || S.settled)
		goto out;
	if (!ap_learn_entry_op(id->uid, true, ap_look_op, &lk))
		goto out;

	want = lk.level;
	gwant = min_t(unsigned int, lk.glevel, AP_LEARN_GLV_MAX);
	if (S.gkhz && READ_ONCE(gpu_learn) && gwant != S.glevel) {
		S.glevel = gwant;
		atomic_long_inc(&st_glv[gwant]);
		ap_gpu_set(ap_glv[gwant].launch_khz, false);
		ap_gresched();
	}

	lo = min_t(unsigned int, READ_ONCE(min_level), AP_LEARN_LV_MAX);
	want = clamp_t(unsigned int, want, lo, AP_LEARN_LV_MAX);
	if (want == AP_LEARN_LV_MAX && S.credit < (s64)ap_ext_cost()) {
		atomic_long_inc(&st_deny_credit);
		want = AP_LEARN_LV_DEF;
	}

	atomic_long_inc(&st_idents);
	if (!S.finished && want != S.level) {
		S.level = want;
		atomic_long_inc(&st_lv[want]);
		ap_set_floor(ap_lv[want].khz);
		ap_resched();
	}

	ap_drop_pid();
	p = get_pid_task(id->pid, PIDTYPE_TGID);
	if (p) {
		ap_task_stats(p, &S.cpu0, &S.mf0);
		put_task_struct(p);
		S.pid = id->pid;
		id->pid = NULL;
		S.uid = id->uid;
		S.t_ident = jiffies;
		mod_delayed_work(ap_wq, &sample_work,
				 msecs_to_jiffies(READ_ONCE(sample_ms)));
	}
out:
	mutex_unlock(&S.lock);
	put_pid(id->pid);
	kfree(id);
}

static void ap_fb_op(struct ap_learn *l, void *arg)
{
	const struct ap_fb *fb = arg;
	unsigned int hi = READ_ONCE(need_hi_pm);
	unsigned int lo = READ_ONCE(need_lo_pm);
	unsigned int target;
	int d;

	if (lo >= hi)
		lo = hi / 2;

	if (!l->samples) {
		l->cpu_pm = fb->cpu_pm;
		l->majflt = fb->majflt;
	} else {
		d = (int)fb->cpu_pm - (int)l->cpu_pm;
		l->cpu_pm = (u16)((int)l->cpu_pm + d / 4);
		d = (int)fb->majflt - (int)l->majflt;
		l->majflt = (u16)((int)l->majflt + d / 4);
	}
	if (l->samples < U16_MAX)
		l->samples++;

	if (l->samples >= READ_ONCE(learn_samples)) {
		if (l->cpu_pm >= hi)
			target = 4;
		else if (l->cpu_pm >= (hi + lo) / 2)
			target = 3;
		else if (l->cpu_pm >= lo)
			target = 2;
		else if (l->cpu_pm >= lo / 2)
			target = 1;
		else
			target = 0;

		if (target > l->level) {
			l->level++;
			l->lv_up++;
		} else if (target < l->level) {
			l->level--;
			l->lv_down++;
		}
	}

	if (l->pf_hit && l->majflt >= READ_ONCE(mf_hi)) {
		if (l->pf_step < AP_LEARN_PF_MAX)
			l->pf_step++;
	} else if (l->majflt < READ_ONCE(mf_lo)) {
		if (l->pf_step > 1)
			l->pf_step--;
	}
	l->pf_hit = 0;
}

static void ap_sample_fn(struct work_struct *work)
{
	struct task_struct *p;
	struct ap_fb fb;
	unsigned long mf1;
	unsigned int elapsed;
	u64 cpu1;

	mutex_lock(&S.lock);
	if (!S.pid)
		goto out;

	p = get_pid_task(S.pid, PIDTYPE_TGID);
	if (p) {
		ap_task_stats(p, &cpu1, &mf1);
		put_task_struct(p);

		elapsed = jiffies_to_msecs(jiffies - S.t_ident);
		if (elapsed >= 500 && cpu1 >= S.cpu0) {
			fb.cpu_pm = min_t(u64, div_u64(cpu1 - S.cpu0,
						       1000 * elapsed),
					  U16_MAX);
			fb.majflt = mf1 >= S.mf0 ?
				    min_t(unsigned long, mf1 - S.mf0, U16_MAX) : 0;
			if (ap_learn_entry_op(S.uid, false, ap_fb_op, &fb))
				atomic_long_inc(&st_samples);
		}
	}
	ap_drop_pid();
out:
	mutex_unlock(&S.lock);
}

static int ap_launch_cb(struct notifier_block *nb, unsigned long val,
			void *data)
{
	if (!READ_ONCE(ap_ok))
		return NOTIFY_DONE;

	if (val) {
		if (!READ_ONCE(enable))
			return NOTIFY_DONE;
		queue_work(ap_wq, &begin_work);
	} else {
		queue_work(ap_wq, &finish_work);
	}
	return NOTIFY_OK;
}

static struct notifier_block ap_launch_nb = {
	.notifier_call = ap_launch_cb,
};

void ap_learn_uid_changed(uid_t uid)
{
	struct ap_ident *id;

	if (!READ_ONCE(ap_ok) || !READ_ONCE(enable) || !READ_ONCE(learn))
		return;

	id = kmalloc(sizeof(*id), GFP_KERNEL);
	if (!id)
		return;
	id->uid = uid;
	id->pid = get_task_pid(current, PIDTYPE_TGID);
	INIT_WORK(&id->work, ap_ident_fn);
	queue_work(ap_wq, &id->work);
}

void ap_learn_init_entry(struct ap_learn *l)
{
	l->g_level = AP_LEARN_GLV_MAX;
	l->level = AP_LEARN_LV_DEF;
	l->pf_step = AP_LEARN_PF_DEF;
}

unsigned int ap_learn_pf_kb(const struct ap_learn *l, unsigned int max_kb)
{
	if (!READ_ONCE(learn))
		return max_kb;
	return (max_kb / AP_LEARN_PF_DEF) * l->pf_step;
}

static void ap_rp_op(struct ap_learn *l, void *arg)
{
	const struct ap_rp *rp = arg;

	l->pf_pages = min_t(unsigned long, rp->pages, U32_MAX);
	l->pf_hit = rp->hit;
}

void ap_learn_replay_done(uid_t uid, unsigned long pages, bool hit)
{
	struct ap_rp rp = { pages, hit };

	if (READ_ONCE(ap_ok))
		ap_learn_entry_op(uid, false, ap_rp_op, &rp);
}

void ap_learn_reset(void)
{
	mutex_lock(&S.lock);
	S.credit = 0;
	mutex_unlock(&S.lock);
}

static void ap_gh_op(struct ap_learn *l, void *arg)
{
	struct app_gpu_hint *h = arg;

	h->level = l->g_level;
	h->cap_khz = ap_glv[l->g_level].cap_khz;
	h->peak_mhz = l->g_peak;
	h->samples = l->g_samples;
	h->first = l->g_level == AP_LEARN_GLV_MAX && !l->g_down;
}

bool app_learn_gpu_hint(uid_t uid, struct app_gpu_hint *h)
{
	if (!READ_ONCE(ap_ok) || !READ_ONCE(gpu_learn))
		return false;
	if (!ap_learn_entry_op(uid, false, ap_gh_op, h)) {
		h->level = AP_LEARN_GLV_MAX;
		h->cap_khz = ap_glv[AP_LEARN_GLV_MAX].cap_khz;
		h->peak_mhz = 0;
		h->samples = 0;
		h->first = true;
	}

	atomic_long_inc(&st_ghints);
	return true;
}
EXPORT_SYMBOL_GPL(app_learn_gpu_hint);

static void ap_gfb_op(struct ap_learn *l, void *arg)
{
	const struct app_gpu_fb *fb = arg;
	unsigned int peak = min_t(unsigned int, fb->peak_mhz, U16_MAX);
	unsigned int press = min_t(unsigned int, fb->press_pm, 1000);
	unsigned int late = min_t(unsigned int, fb->late_pm, 1000);
	unsigned int lo = READ_ONCE(gpu_late_lo);
	int d;

	if (l->g_level == AP_LEARN_GLV_MAX && !l->g_down) {
		if (l->g_first < U8_MAX)
			l->g_first++;
		atomic_long_inc(&st_gfirst);
	}

	if (!l->g_samples) {
		l->g_peak = peak;
	} else {
		d = (int)peak - (int)l->g_peak;
		l->g_peak = (u16)((int)l->g_peak + d / 4);
	}
	l->g_press = press;
	l->g_late = late;
	if (l->g_samples < U16_MAX)
		l->g_samples++;
	l->g_cost += fb->cost;
	l->g_base += fb->base;

	if (press >= READ_ONCE(gpu_press_hi) || late >= READ_ONCE(gpu_late_hi)) {
		if (l->g_level < AP_LEARN_GLV_MAX) {
			l->g_level++;
			l->g_up++;
		}
		l->g_hold = min_t(unsigned int, READ_ONCE(gpu_hold), U8_MAX);
	} else if (late < lo && press < lo) {
		if (l->g_hold) {
			l->g_hold--;
		} else if (l->g_level > 0) {
			l->g_level--;
			l->g_down++;
		}
	}
}

void app_learn_gpu_session(uid_t uid, const struct app_gpu_fb *fb)
{
	if (!READ_ONCE(ap_ok) || !READ_ONCE(gpu_learn))
		return;

	if (ap_learn_entry_op(uid, true, ap_gfb_op, (void *)fb))
		atomic_long_inc(&st_gsessions);
}
EXPORT_SYMBOL_GPL(app_learn_gpu_session);

static int ap_gfmt(char *buf, int len, uid_t uid, const struct ap_learn *l)
{
	unsigned int pct = l->g_base ? div64_u64(l->g_cost * 100, l->g_base) :
				       100;

	return sysfs_emit_at(buf, len,
			     "uid %u glevel %u launch_khz %u hold_ms %u "
			     "cap_khz %u peak_mhz %u press_pm %u late_pm %u "
			     "samples %u first %u hold %u up %u down %u "
			     "cost_pct %u\n",
			     uid, l->g_level, ap_glv[l->g_level].launch_khz,
			     ap_glv[l->g_level].hold_ms,
			     ap_glv[l->g_level].cap_khz, l->g_peak,
			     l->g_press, l->g_late, l->g_samples, l->g_first,
			     l->g_hold, l->g_up, l->g_down, pct);
}

static int ap_fmt(char *buf, int len, uid_t uid, const struct ap_learn *l)
{
	unsigned int pct = l->base ? div64_u64(l->cost * 100, l->base) : 100;

	return sysfs_emit_at(buf, len,
			     "uid %u level %u floor_khz %u hold_ms %u+%u "
			     "cpu_pm %u majflt %u samples %u pf_pct %u "
			     "replay_pages %u pf_hit %u up %u down %u "
			     "cost_pct %u\n",
			     uid, l->level, ap_lv[l->level].khz,
			     ap_lv[l->level].cap_ms, ap_lv[l->level].ext_ms,
			     l->cpu_pm, l->majflt, l->samples,
			     l->pf_step * 100 / AP_LEARN_PF_DEF,
			     l->pf_pages, l->pf_hit, l->lv_up, l->lv_down,
			     pct);
}

static ssize_t learned_show(struct kobject *kobj,
			    struct kobj_attribute *attr, char *buf)
{
	return ap_learn_foreach(buf, 0, ap_fmt);
}

static ssize_t learn_stats_show(struct kobject *kobj,
				struct kobj_attribute *attr, char *buf)
{
	u64 cost = atomic64_read(&st_cost);
	u64 base = atomic64_read(&st_base);
	unsigned int pct = base ? div64_u64(cost * 100, base) : 100;

	return sysfs_emit(buf,
			  "credit %lld\ncredit_max %llu\nbegins %ld\n"
			  "finishes %ld\nidents %ld\nsamples %ld\n"
			  "deny_credit %ld\nufc_fail %ld\ncost %llu\n"
			  "base %llu\ncost_pct %u\nlv0 %ld\nlv1 %ld\n"
			  "lv2 %ld\nlv3 %ld\nlv4 %ld\nfloor_khz %u\n",
			  (long long)READ_ONCE(S.credit), ap_ext_cost() * 8,
			  atomic_long_read(&st_begins),
			  atomic_long_read(&st_finishes),
			  atomic_long_read(&st_idents),
			  atomic_long_read(&st_samples),
			  atomic_long_read(&st_deny_credit),
			  atomic_long_read(&st_ufc_fail), cost, base, pct,
			  atomic_long_read(&st_lv[0]),
			  atomic_long_read(&st_lv[1]),
			  atomic_long_read(&st_lv[2]),
			  atomic_long_read(&st_lv[3]),
			  atomic_long_read(&st_lv[4]),
			  READ_ONCE(S.khz));
}

static ssize_t gpu_learned_show(struct kobject *kobj,
				struct kobj_attribute *attr, char *buf)
{
	return ap_learn_foreach(buf, 0, ap_gfmt);
}

static ssize_t gpu_learn_stats_show(struct kobject *kobj,
				    struct kobj_attribute *attr, char *buf)
{
	return sysfs_emit(buf,
			  "sessions %ld\nfirst_sessions %ld\nhints %ld\n"
			  "launch_set %ld\nlaunch_fail %ld\nglv0 %ld\nglv1 %ld\nglv2 %ld\n"
			  "glv3 %ld\nglv4 %ld\nlaunch_floor_khz %u\n",
			  atomic_long_read(&st_gsessions),
			  atomic_long_read(&st_gfirst),
			  atomic_long_read(&st_ghints),
			  atomic_long_read(&st_gset),
			  atomic_long_read(&st_gfail),
			  atomic_long_read(&st_glv[0]),
			  atomic_long_read(&st_glv[1]),
			  atomic_long_read(&st_glv[2]),
			  atomic_long_read(&st_glv[3]),
			  atomic_long_read(&st_glv[4]),
			  READ_ONCE(S.gkhz));
}

static struct kobj_attribute learned_attr = __ATTR_RO(learned);
static struct kobj_attribute learn_stats_attr = __ATTR_RO(learn_stats);
static struct kobj_attribute gpu_learned_attr = __ATTR_RO(gpu_learned);
static struct kobj_attribute gpu_learn_stats_attr = __ATTR_RO(gpu_learn_stats);

static struct attribute *ap_learn_attrs[] = {
	&learned_attr.attr,
	&learn_stats_attr.attr,
	&gpu_learned_attr.attr,
	&gpu_learn_stats_attr.attr,
	NULL,
};

static const struct attribute_group ap_learn_group = {
	.attrs = ap_learn_attrs,
};

int ap_learn_init(struct kobject *kobj)
{
	ap_wq = alloc_ordered_workqueue("app_boost", 0);
	if (!ap_wq)
		return -ENOMEM;

	INIT_WORK(&begin_work, ap_begin_fn);
	INIT_WORK(&finish_work, ap_finish_fn);
	INIT_DELAYED_WORK(&rel_work, ap_rel_fn);
	INIT_DELAYED_WORK(&sample_work, ap_sample_fn);
	INIT_DELAYED_WORK(&grel_work, ap_grel_fn);

	if (kobj && sysfs_create_group(kobj, &ap_learn_group))
		pr_warn("app_learn: sysfs registration failed\n");

	am_app_launch_notifier_register(&ap_launch_nb);
	WRITE_ONCE(ap_ok, true);
	return 0;
}
