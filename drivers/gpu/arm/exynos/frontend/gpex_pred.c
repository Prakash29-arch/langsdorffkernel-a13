// SPDX-License-Identifier: GPL-2.0
/*
 * Per frame GPU work predictor.
 *
 * The work the GPU did is its real busy time, the pm metrics intervals
 * with a job on a slot, which never overlap, times the clock they ran
 * at (kilocycles). Summing atom run times instead would count the queue
 * wait and the vertex and fragment slots twice, and the longer a frame
 * takes the more it would count, so a high clock would feed itself. The
 * atoms only decide which context a share of the busy time belongs to.
 * The out fence of a frame (the fence trigger soft job) closes the frame
 * of that context. The work of a frame over the time since the previous
 * frame is the demand of the context in MHz, tracked with a fast attack
 * and slow decay EMA. The demand of all active contexts, divided by the
 * target busy share, is the clock that finishes the next frame in time,
 * and a minimum clock lock is put on it before the next frame starts.
 *
 * The reactive governor stays in charge. This only gives it a floor, the
 * TMU and SSRM ceilings still win because a max lock always beats a min
 * lock in gpu_check_target_clock(). Raising the floor is immediate. A
 * GPU that stays busy for PRED_SAT_FRAMES frames in a row moves the
 * floor one step above the current clock. Lowering the floor takes a
 * whole window since the last raise, and then it goes to the 75th
 * percentile of the floors of the window, so a single spike does not
 * hold it up. The floor is dropped when no frame arrives for
 * PRED_IDLE_MS.
 *
 * The uid that owns the biggest demand is the app. app_learn keeps one
 * level per uid: it caps the floor, seeds it for the first frames of
 * a session and moves from the sessions reported back here. An unknown
 * uid starts at the top level and has to prove each step down. The energy
 * of every floor, launch floors included, is charged against the legacy
 * HAL boost (754 MHz while the app is active and for 1.5 s per launch).
 * Savings build a credit, only the top level above the legacy clock
 * needs it, so the total never exceeds the fixed boost.
 */

#include <linux/cred.h>
#include <linux/ktime.h>
#include <linux/math64.h>
#include <linux/module.h>
#include <linux/moduleparam.h>
#include <linux/mutex.h>
#include <linux/spinlock.h>
#include <linux/workqueue.h>
#include <linux/app_learn_gpu.h>

#include <gpex_pred.h>
#include <gpex_clock.h>
#include <gpex_utils.h>

#define PRED_MIN_PERIOD_US	2000
#define PRED_MAX_PERIOD_US	100000
#define PRED_ACTIVE_NS		(100 * NSEC_PER_MSEC)
#define PRED_IDLE_MS		150
#define PRED_EP_MS		400
#define PRED_REARM_NS		(20 * NSEC_PER_MSEC)
#define PRED_DOWN_WIN_NS	(160 * NSEC_PER_MSEC)
#define PRED_WARM_FRAMES	2
#define PRED_SAT_FRAMES		3
#define PRED_WIN_MAX		32
#define PRED_SEED_FRAMES	12
#define PRED_EP_MIN_FRAMES	30
#define PRED_SWITCH_FRAMES	8
#define PRED_DEF_CAP_KHZ	1001000
#define PRED_LEGACY_KHZ		754000
#define PRED_LEGACY_MS		1500
#define PRED_CREDIT_MS		6000
#define PRED_TOP_NEED_MS	1500
#define PRED_UID_MIN		10000
#define PRED_UID_MAX		19999

static bool pred_enable = true;
module_param_named(gpu_pred_enable, pred_enable, bool, 0644);
MODULE_PARM_DESC(gpu_pred_enable, "put a per frame predicted minimum clock under the GPU governor");

static unsigned int pred_target = 85;
module_param_named(gpu_pred_target, pred_target, uint, 0644);
MODULE_PARM_DESC(gpu_pred_target, "busy share in percent the predicted clock aims for");

static struct {
	spinlock_t lock;
	struct mutex apply_lock;
	struct list_head ctxs;
	struct workqueue_struct *wq;
	struct work_struct apply_work;
	struct work_struct hint_work;
	struct delayed_work idle_work;
	struct delayed_work ep_work;
	bool ready;

	/* frame floor, lock */
	unsigned int want_khz;
	unsigned int win_s[PRED_WIN_MAX];
	unsigned int win_n;
	u64 win_ns;
	unsigned int cap_raw;
	unsigned int cap_khz;
	unsigned int seed_khz;
	unsigned int launch_khz;
	unsigned int applied_khz;
	bool active;
	u64 arm_ns;

	/* session of the dominant uid, lock */
	bool ep_on;
	uid_t ep_uid;
	unsigned int ep_switch;
	u32 ep_frames;
	u32 ep_capped;
	u32 ep_late;
	u32 ep_peak;
	u64 ep_cost0;
	u64 ep_base0;

	/* busy time of the GPU and atom weights, atomics */
	atomic64_t busy_ns;
	atomic64_t busy_nk;
	atomic64_t wt;

	/* last frame, lock */
	unsigned int busy_mhz;
	unsigned int sat_streak;

	/* energy in f * V^2 * ms units, lock */
	u64 t_acc;
	u64 cost;
	u64 base;
	s64 credit;

	atomic_long_t st_frames;
	atomic_long_t st_late;
	atomic_long_t st_ups;
	atomic_long_t st_downs;
	atomic_long_t st_locks;
	atomic_long_t st_eps;
	atomic_long_t st_reports;
	atomic_long_t st_hints;
	atomic_long_t st_first;
	atomic_long_t st_sat;
	atomic_long_t st_deny;
} P;

static u64 pred_w(unsigned int khz)
{
	int v = gpex_clock_get_voltage(khz);
	u64 mv;

	if (v <= 0)
		mv = 800;
	else
		mv = v > 5000 ? v / 1000 : v;

	return (u64)(khz / 1000) * mv * mv / 1000;
}

static void pred_credit_add(s64 d)
{
	s64 max = (s64)(PRED_CREDIT_MS * pred_w(PRED_LEGACY_KHZ));

	P.credit = clamp_t(s64, P.credit + d, 0, max);
}

/* P.lock held */
static void pred_accrue(u64 now)
{
	u64 ms = div_u64(now - P.t_acc, NSEC_PER_MSEC);
	u64 dc = 0, db = 0;

	if (!ms)
		return;
	P.t_acc += ms * NSEC_PER_MSEC;

	if (P.applied_khz)
		dc = ms * pred_w(P.applied_khz);
	if (P.active)
		db = ms * pred_w(PRED_LEGACY_KHZ);

	P.cost += dc;
	P.base += db;
	pred_credit_add((s64)db - (s64)dc);
}

static bool pred_app_uid(uid_t uid)
{
	return uid >= PRED_UID_MIN && uid <= PRED_UID_MAX;
}

/* P.lock held */
static void pred_update_cap(void)
{
	unsigned int cap = P.cap_raw ? P.cap_raw : PRED_DEF_CAP_KHZ;
	int max = gpex_clock_get_max_clock();

	if (max > 0 && cap > (unsigned int)max)
		cap = max;

	if (cap > PRED_DEF_CAP_KHZ) {
		u64 need = PRED_TOP_NEED_MS *
			   (pred_w(cap) - pred_w(PRED_LEGACY_KHZ));

		if (P.credit < (s64)need) {
			cap = PRED_DEF_CAP_KHZ;
			atomic_long_inc(&P.st_deny);
		}
	}
	P.cap_khz = cap;
}

static void pred_apply_fn(struct work_struct *work)
{
	unsigned long flags;
	unsigned int want, max_lock;
	int ret;

	mutex_lock(&P.apply_lock);

	spin_lock_irqsave(&P.lock, flags);
	pred_accrue(ktime_get_ns());
	pred_update_cap();
	want = READ_ONCE(pred_enable) ? max(P.want_khz, P.launch_khz) : 0;
	spin_unlock_irqrestore(&P.lock, flags);

	max_lock = gpex_clock_get_max_lock();
	if (want && max_lock > 0 && want > max_lock)
		want = max_lock;

	if (want != P.applied_khz) {
		if (want)
			ret = gpex_clock_lock_clock(GPU_CLOCK_MIN_LOCK, PRED_LOCK, want);
		else
			ret = gpex_clock_lock_clock(GPU_CLOCK_MIN_UNLOCK, PRED_LOCK, 0);

		if (!ret) {
			spin_lock_irqsave(&P.lock, flags);
			P.applied_khz = want;
			spin_unlock_irqrestore(&P.lock, flags);
			atomic_long_inc(&P.st_locks);
		}
	}

	mutex_unlock(&P.apply_lock);
}

static void pred_idle_fn(struct work_struct *work)
{
	unsigned long flags;

	spin_lock_irqsave(&P.lock, flags);
	pred_accrue(ktime_get_ns());
	P.active = false;
	P.want_khz = 0;
	P.win_n = 0;
	P.win_ns = 0;
	spin_unlock_irqrestore(&P.lock, flags);

	pred_apply_fn(NULL);
}

static void pred_ep_fn(struct work_struct *work)
{
	struct app_gpu_fb fb = {};
	unsigned long flags;
	uid_t uid = 0;
	u32 frames = 0, capped = 0, late = 0;

	spin_lock_irqsave(&P.lock, flags);
	if (P.ep_on) {
		pred_accrue(ktime_get_ns());
		uid = P.ep_uid;
		frames = P.ep_frames;
		capped = P.ep_capped;
		late = P.ep_late;
		fb.peak_mhz = P.ep_peak;
		fb.cost = P.cost - P.ep_cost0;
		fb.base = P.base - P.ep_base0;
		P.ep_on = false;
		P.ep_uid = 0;
		P.cap_raw = 0;
		P.cap_khz = 0;
		P.seed_khz = 0;
	}
	spin_unlock_irqrestore(&P.lock, flags);

	if (!pred_app_uid(uid) || frames < PRED_EP_MIN_FRAMES)
		return;

	fb.frames = frames;
	fb.press_pm = div_u64((u64)capped * 1000, frames);
	fb.late_pm = div_u64((u64)late * 1000, frames);
	app_learn_gpu_session(uid, &fb);
	atomic_long_inc(&P.st_reports);
}

static void pred_hint_fn(struct work_struct *work)
{
	struct app_gpu_hint h;
	unsigned long flags;
	unsigned int seed = 0;
	uid_t uid;
	int clk;

	spin_lock_irqsave(&P.lock, flags);
	uid = P.ep_on ? P.ep_uid : 0;
	spin_unlock_irqrestore(&P.lock, flags);

	if (!pred_app_uid(uid) || !app_learn_gpu_hint(uid, &h))
		return;

	if (h.first) {
		clk = gpex_clock_get_max_clock();
		if (clk > gpex_clock_get_min_clock())
			seed = clk;
		atomic_long_inc(&P.st_first);
	} else if (h.samples >= 2) {
		clk = gpex_get_valid_gpu_clock(h.peak_mhz * 750, true);
		if (clk > gpex_clock_get_min_clock())
			seed = clk;
	}

	spin_lock_irqsave(&P.lock, flags);
	if (P.ep_on && P.ep_uid == uid) {
		P.cap_raw = h.cap_khz;
		P.seed_khz = seed;
	}
	spin_unlock_irqrestore(&P.lock, flags);

	atomic_long_inc(&P.st_hints);
	pred_apply_fn(NULL);
}

void gpex_pred_launch_floor(unsigned int khz, bool begin)
{
	unsigned long flags;

	if (!READ_ONCE(P.ready))
		return;

	spin_lock_irqsave(&P.lock, flags);
	pred_accrue(ktime_get_ns());
	if (begin) {
		P.base += PRED_LEGACY_MS * pred_w(PRED_LEGACY_KHZ);
		pred_credit_add((s64)(PRED_LEGACY_MS * pred_w(PRED_LEGACY_KHZ)));
	}
	P.launch_khz = READ_ONCE(pred_enable) ? khz : 0;
	spin_unlock_irqrestore(&P.lock, flags);

	queue_work(P.wq, &P.apply_work);
}
EXPORT_SYMBOL_GPL(gpex_pred_launch_floor);

void gpex_pred_ctx_init(struct platform_context *pctx)
{
	struct gpex_pred_ctx *c;
	unsigned long flags;

	if (!pctx || !READ_ONCE(P.ready))
		return;

	c = &pctx->pred;
	INIT_LIST_HEAD(&c->node);
	atomic64_set(&c->wt, 0);
	c->uid = __kuid_val(current_euid());

	spin_lock_irqsave(&P.lock, flags);
	list_add(&c->node, &P.ctxs);
	c->listed = true;
	spin_unlock_irqrestore(&P.lock, flags);
}

void gpex_pred_ctx_term(struct platform_context *pctx)
{
	struct gpex_pred_ctx *c;
	unsigned long flags;

	if (!pctx)
		return;

	c = &pctx->pred;
	spin_lock_irqsave(&P.lock, flags);
	if (c->listed) {
		list_del(&c->node);
		c->listed = false;
	}
	spin_unlock_irqrestore(&P.lock, flags);
}

void gpex_pred_job_done(struct platform_context *pctx, u64 ns_spent)
{
	if (!pctx || !READ_ONCE(pred_enable))
		return;

	atomic64_add(ns_spent, &pctx->pred.wt);
	atomic64_add(ns_spent, &P.wt);
}

void gpex_pred_busy(bool gpu_active, u64 ns)
{
	int khz;

	if (!gpu_active || !READ_ONCE(pred_enable))
		return;

	khz = gpex_clock_get_cur_clock();
	if (khz <= 0)
		return;

	atomic64_add(ns, &P.busy_ns);
	atomic64_add(ns * (u64)khz, &P.busy_nk);
}

/* P.lock held, 75th percentile of the floors of the window */
static unsigned int pred_win_p75(void)
{
	unsigned int i, j, v, n = P.win_n;

	for (i = 1; i < n; i++) {
		v = P.win_s[i];
		for (j = i; j > 0 && P.win_s[j - 1] > v; j--)
			P.win_s[j] = P.win_s[j - 1];
		P.win_s[j] = v;
	}

	return n ? P.win_s[(3 * n + 3) / 4 - 1] : 0;
}

void gpex_pred_frame_end(struct platform_context *pctx)
{
	struct gpex_pred_ctx *c, *it;
	unsigned long flags;
	u64 now, prev, delta_us, bn, bk, wg, w, wd, d_ns, d_nk;
	unsigned int target, sample, share_pm, sum = 0, dom = 0, dom_d = 0;
	unsigned int dem_khz, req_khz, floor_khz, raw_khz, cap, max_lock, up, max_mhz;
	bool sat = false, fresh = false, capped = false, queue = false, mine;
	int clk, cur;

	if (!pctx || !READ_ONCE(pred_enable) || !READ_ONCE(P.ready))
		return;

	cur = gpex_clock_get_cur_clock();
	if (cur <= 0)
		return;

	c = &pctx->pred;
	now = ktime_get_ns();

	spin_lock_irqsave(&P.lock, flags);

	prev = c->last_ns;
	delta_us = div_u64(now - prev, NSEC_PER_USEC);
	if (prev && delta_us < PRED_MIN_PERIOD_US)
		goto out;

	bn = atomic64_read(&P.busy_ns);
	bk = atomic64_read(&P.busy_nk);
	wg = atomic64_read(&P.wt);
	w = atomic64_xchg(&c->wt, 0);
	d_ns = bn - c->busy_ns0;
	d_nk = bk - c->busy_nk0;
	wd = max(wg - c->wt0, w);
	c->busy_ns0 = bn;
	c->busy_nk0 = bk;
	c->wt0 = wg;
	c->last_ns = now;

	if (!prev || delta_us > PRED_MAX_PERIOD_US) {
		c->frames = 0;
		c->demand_mhz = 0;
		c->sat_streak = 0;
		fresh = true;
	}

	if (!fresh) {
		max_mhz = max(gpex_clock_get_max_clock(), cur) / 1000;

		/* the whole GPU was busy, whoever the work belongs to */
		if (d_ns * 100 >= delta_us * NSEC_PER_USEC * 95) {
			sat = true;
			if (c->sat_streak < U8_MAX)
				c->sat_streak++;
		} else {
			c->sat_streak = 0;
		}

		/* this context's share of the busy kilocycles of the window */
		share_pm = wd ? div64_u64(w * 1000, wd) : 0;
		sample = min_t(u64, div64_u64(d_nk * share_pm, delta_us * 1000000000ULL), max_mhz);

		if (!c->frames)
			c->demand_mhz = sample;
		else if (sample > c->demand_mhz)
			c->demand_mhz += (sample - c->demand_mhz) / 2;
		else
			c->demand_mhz -= (c->demand_mhz - sample) / 8;
		if (c->frames < U16_MAX)
			c->frames++;
	}

	list_for_each_entry(it, &P.ctxs, node) {
		if (it->frames < PRED_WARM_FRAMES || now - it->last_ns > PRED_ACTIVE_NS)
			continue;
		sum += it->demand_mhz;
		if (pred_app_uid(it->uid) && it->demand_mhz >= dom_d) {
			dom = it->uid;
			dom_d = it->demand_mhz;
		}
	}
	P.busy_mhz = sum;
	P.sat_streak = c->sat_streak;

	if (!P.active) {
		pred_accrue(now);
		P.active = true;
	}
	if (!P.ep_on) {
		P.ep_on = true;
		P.ep_uid = dom;
		P.ep_switch = 0;
		P.ep_frames = 0;
		P.ep_capped = 0;
		P.ep_late = 0;
		P.ep_peak = 0;
		P.cap_raw = 0;
		P.cap_khz = 0;
		P.seed_khz = 0;
		P.ep_cost0 = P.cost;
		P.ep_base0 = P.base;
		P.base += PRED_LEGACY_MS * pred_w(PRED_LEGACY_KHZ);
		pred_credit_add((s64)(PRED_LEGACY_MS * pred_w(PRED_LEGACY_KHZ)));
		atomic_long_inc(&P.st_eps);
		if (dom)
			queue_work(P.wq, &P.hint_work);
	} else if (dom && !P.ep_uid) {
		P.ep_uid = dom;
		queue_work(P.wq, &P.hint_work);
	} else if (dom && dom != P.ep_uid) {
		if (++P.ep_switch >= PRED_SWITCH_FRAMES) {
			P.ep_switch = 0;
			mod_delayed_work(P.wq, &P.ep_work, 0);
		}
	} else {
		P.ep_switch = 0;
	}

	target = clamp_t(unsigned int, READ_ONCE(pred_target), 50, 100);
	dem_khz = div_u64((u64)sum * 100 * 1000, target);
	req_khz = dem_khz;
	if (sat && !fresh && c->sat_streak >= PRED_SAT_FRAMES) {
		clk = gpex_get_valid_gpu_clock(cur + 1, true);
		up = clk > 0 ? clk : 0;
		if (up > req_khz)
			req_khz = up;
		atomic_long_inc(&P.st_sat);
	}

	clk = req_khz ? gpex_get_valid_gpu_clock(req_khz, true) : 0;
	raw_khz = clk > 0 ? clk : gpex_clock_get_max_clock();
	if (!req_khz)
		raw_khz = 0;

	cap = P.cap_khz ? P.cap_khz : PRED_DEF_CAP_KHZ;
	floor_khz = raw_khz;
	if (floor_khz > cap) {
		floor_khz = cap;
		capped = true;
	}
	max_lock = gpex_clock_get_max_lock();
	if (max_lock > 0 && floor_khz > max_lock) {
		floor_khz = max_lock;
		capped = false;
	}
	if (P.ep_frames < PRED_SEED_FRAMES && P.seed_khz > floor_khz)
		floor_khz = min(P.seed_khz, cap);
	if (floor_khz <= (unsigned int)gpex_clock_get_min_clock())
		floor_khz = 0;

	mine = !P.ep_uid || c->uid == P.ep_uid;
	if (mine && !fresh) {
		P.ep_frames++;
		if (capped)
			P.ep_capped++;
		if (dem_khz / 1000 > P.ep_peak)
			P.ep_peak = dem_khz / 1000;
		if (dem_khz > (unsigned int)(cur + cur / 16)) {
			P.ep_late++;
			atomic_long_inc(&P.st_late);
		}
	}
	atomic_long_inc(&P.st_frames);

	if (floor_khz > P.want_khz) {
		P.want_khz = floor_khz;
		P.win_ns = now;
		P.win_n = 0;
		atomic_long_inc(&P.st_ups);
		queue = true;
	} else {
		if (P.win_n < PRED_WIN_MAX)
			P.win_s[P.win_n++] = floor_khz;
		if (!P.win_ns)
			P.win_ns = now;
		if (now - P.win_ns >= PRED_DOWN_WIN_NS) {
			floor_khz = pred_win_p75();
			if (floor_khz < P.want_khz) {
				P.want_khz = floor_khz;
				atomic_long_inc(&P.st_downs);
				queue = true;
			}
			P.win_ns = now;
			P.win_n = 0;
		}
	}

	if (now - P.arm_ns > PRED_REARM_NS) {
		P.arm_ns = now;
		mod_delayed_work(P.wq, &P.idle_work, msecs_to_jiffies(PRED_IDLE_MS));
		mod_delayed_work(P.wq, &P.ep_work, msecs_to_jiffies(PRED_EP_MS));
	}

	if (queue)
		queue_work(P.wq, &P.apply_work);
out:
	spin_unlock_irqrestore(&P.lock, flags);
}

GPEX_STATIC ssize_t show_pred_state(char *buf)
{
	unsigned long flags;
	ssize_t len = 0;
	unsigned int pct;
	s64 credit, credit_max;
	u64 cost, base;
	bool ep_on;
	uid_t ep_uid;
	u32 ep_frames, ep_capped, ep_late, ep_peak;
	unsigned int want, launch, applied, cap, seed, busy_mhz, sat_streak;

	spin_lock_irqsave(&P.lock, flags);
	credit = P.credit;
	cost = P.cost;
	base = P.base;
	ep_on = P.ep_on;
	ep_uid = P.ep_uid;
	ep_frames = P.ep_frames;
	ep_capped = P.ep_capped;
	ep_late = P.ep_late;
	ep_peak = P.ep_peak;
	busy_mhz = P.busy_mhz;
	sat_streak = P.sat_streak;
	want = P.want_khz;
	launch = P.launch_khz;
	applied = P.applied_khz;
	cap = P.cap_khz;
	seed = P.seed_khz;
	spin_unlock_irqrestore(&P.lock, flags);

	credit_max = (s64)(PRED_CREDIT_MS * pred_w(PRED_LEGACY_KHZ));
	pct = base ? div64_u64(cost * 100, base) : 100;

	len += snprintf(buf + len, PAGE_SIZE - len,
			"enable %d target %u want_khz %u launch_khz %u applied_khz %u cap_khz %u "
			"seed_khz %u ep_on %d ep_uid %u ep_frames %u ep_capped %u ep_late %u "
			"ep_peak_mhz %u busy_mhz %u sat_streak %u credit %lld credit_max %lld "
			"cost_pct %u frames %ld late %ld ups %ld downs %ld sat_steps %ld locks %ld "
			"episodes %ld reports %ld hints %ld first_hints %ld deny_credit %ld",
			READ_ONCE(pred_enable), READ_ONCE(pred_target), want, launch, applied, cap,
			seed, ep_on, ep_uid, ep_frames, ep_capped, ep_late, ep_peak, busy_mhz,
			sat_streak, (long long)credit,
			(long long)credit_max, pct, atomic_long_read(&P.st_frames),
			atomic_long_read(&P.st_late), atomic_long_read(&P.st_ups),
			atomic_long_read(&P.st_downs), atomic_long_read(&P.st_sat),
			atomic_long_read(&P.st_locks), atomic_long_read(&P.st_eps),
			atomic_long_read(&P.st_reports), atomic_long_read(&P.st_hints),
			atomic_long_read(&P.st_first), atomic_long_read(&P.st_deny));

	return gpex_utils_sysfs_endbuf(buf, len);
}
CREATE_SYSFS_KOBJECT_READ_FUNCTION(show_pred_state)

int gpex_pred_init(void)
{
	spin_lock_init(&P.lock);
	mutex_init(&P.apply_lock);
	INIT_LIST_HEAD(&P.ctxs);

	P.wq = alloc_workqueue("g3d_pred", WQ_HIGHPRI | WQ_UNBOUND, 1);
	if (!P.wq)
		return -ENOMEM;

	INIT_WORK(&P.apply_work, pred_apply_fn);
	INIT_WORK(&P.hint_work, pred_hint_fn);
	INIT_DELAYED_WORK(&P.idle_work, pred_idle_fn);
	INIT_DELAYED_WORK(&P.ep_work, pred_ep_fn);
	P.t_acc = ktime_get_ns();

	GPEX_UTILS_SYSFS_KOBJECT_FILE_ADD_RO(gpu_pred, show_pred_state);

	WRITE_ONCE(P.ready, true);
	return 0;
}

void gpex_pred_term(void)
{
	WRITE_ONCE(P.ready, false);
	if (!P.wq)
		return;

	cancel_delayed_work_sync(&P.idle_work);
	cancel_delayed_work_sync(&P.ep_work);
	cancel_work_sync(&P.hint_work);
	cancel_work_sync(&P.apply_work);
	destroy_workqueue(P.wq);
	P.wq = NULL;

	gpex_clock_lock_clock(GPU_CLOCK_MIN_UNLOCK, PRED_LOCK, 0);
	P.applied_khz = 0;
}
