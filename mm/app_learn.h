/* SPDX-License-Identifier: GPL-2.0 */
#ifndef _MM_APP_LEARN_H
#define _MM_APP_LEARN_H

#include <linux/kobject.h>
#include <linux/types.h>

struct task_struct;

enum ap_launch_stat {
	AP_ST_COLD,
	AP_ST_WARM,
	AP_ST_SETTLE,
	AP_ST_CAP,
	AP_ST_ABORT,
	AP_ST_NR,
};

void ap_launch_stat_inc(enum ap_launch_stat which);

#ifdef CONFIG_APP_LAUNCH_LEARN

#define AP_LEARN_LV_MAX		4
#define AP_LEARN_LV_DEF		3
#define AP_LEARN_PF_MAX		6
#define AP_LEARN_PF_DEF		4
#define AP_LEARN_GLV_MAX	4
#define AP_LEARN_GLV_DEF	3

/* Per-uid learned state, embedded in struct ap_entry (ap_mutex). */
struct ap_learn {
	u16 cpu_pm;
	u16 majflt;
	u16 dur_ms;
	u16 samples;
	u8 level;
	u8 pf_step;
	u8 pf_hit;
	u32 pf_pages;
	u16 lv_up;
	u16 lv_down;
	u64 cost;
	u64 base;
	u16 g_peak;
	u16 g_press;
	u16 g_late;
	u16 g_samples;
	u8 g_level;
	u8 g_hold;
	u8 g_first;
	u16 g_up;
	u16 g_down;
	u64 g_cost;
	u64 g_base;
};

int ap_learn_init(struct kobject *kobj);
void ap_learn_reset(void);
void ap_learn_launch_begin(uid_t uid, struct task_struct *leader, bool cold);
void ap_learn_launch_abort(pid_t tgid);
void ap_learn_init_entry(struct ap_learn *l);
unsigned int ap_learn_pf_kb(const struct ap_learn *l, unsigned int max_kb);
void ap_learn_replay_done(uid_t uid, unsigned long pages, bool hit);

/* Implemented by app_prefetch.c, take ap_mutex around @op. */
bool ap_learn_entry_op(uid_t uid, bool create,
		       void (*op)(struct ap_learn *l, void *arg), void *arg);
int ap_learn_foreach(char *buf, int len,
		     int (*fn)(char *buf, int len, uid_t uid,
			       const struct ap_learn *l));
#else
struct ap_learn {
};

static inline int ap_learn_init(struct kobject *kobj)
{
	return 0;
}

static inline void ap_learn_reset(void)
{
}

static inline void ap_learn_launch_begin(uid_t uid,
					 struct task_struct *leader, bool cold)
{
}

static inline void ap_learn_launch_abort(pid_t tgid)
{
}

static inline void ap_learn_init_entry(struct ap_learn *l)
{
}

static inline unsigned int ap_learn_pf_kb(const struct ap_learn *l,
					  unsigned int max_kb)
{
	return max_kb;
}

static inline void ap_learn_replay_done(uid_t uid, unsigned long pages,
					bool hit)
{
}
#endif

#endif /* _MM_APP_LEARN_H */
