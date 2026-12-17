/* SPDX-License-Identifier: GPL-2.0 */
#ifndef _LINUX_APP_LEARN_GPU_H
#define _LINUX_APP_LEARN_GPU_H

#include <linux/types.h>

/*
 * What the learner knows about a uid before the GPU frames show up.
 * first is set while nothing below the top level has been proven yet.
 */
struct app_gpu_hint {
	unsigned int level;
	unsigned int cap_khz;
	unsigned int peak_mhz;
	unsigned int samples;
	bool first;
};

/*
 * One continuous stretch of GPU frames of a uid, measured by the driver.
 * press_pm is the permille of frames that wanted a clock above the cap,
 * late_pm the permille of frames that wanted more than the clock they got.
 */
struct app_gpu_fb {
	unsigned int peak_mhz;
	unsigned int press_pm;
	unsigned int late_pm;
	unsigned int frames;
	u64 cost;
	u64 base;
};

#ifdef CONFIG_APP_LAUNCH_LEARN
bool app_learn_gpu_hint(uid_t uid, struct app_gpu_hint *h);
void app_learn_gpu_session(uid_t uid, const struct app_gpu_fb *fb);
#else
static inline bool app_learn_gpu_hint(uid_t uid, struct app_gpu_hint *h)
{
	return false;
}

static inline void app_learn_gpu_session(uid_t uid,
					 const struct app_gpu_fb *fb)
{
}
#endif

/* Provided by the mali_kbase module, resolved with symbol_get(). */
void gpex_pred_launch_floor(unsigned int khz, bool begin);

#endif /* _LINUX_APP_LEARN_GPU_H */
