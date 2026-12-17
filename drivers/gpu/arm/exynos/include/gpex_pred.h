/* SPDX-License-Identifier: GPL-2.0 */

#ifndef _MALI_EXYNOS_PRED_H_
#define _MALI_EXYNOS_PRED_H_

#include <linux/atomic.h>
#include <linux/list.h>
#include <linux/types.h>

struct platform_context;

/* per kbase context, embedded in struct platform_context */
struct gpex_pred_ctx {
	struct list_head node;
	atomic64_t wt;
	u64 last_ns;
	u64 busy_ns0;
	u64 busy_nk0;
	u64 wt0;
	u32 demand_mhz;
	u32 uid;
	u16 frames;
	u8 sat_streak;
	bool listed;
};

#if IS_ENABLED(CONFIG_MALI_EXYNOS_FRAME_PREDICT)
/**
 * gpex_pred_init() - set up the per frame GPU work predictor
 *
 * Return: 0 on success
 */
int gpex_pred_init(void);

/**
 * gpex_pred_term() - release the predictor floor and tear it down
 */
void gpex_pred_term(void);

/**
 * gpex_pred_ctx_init() - register a context, remembers the uid of the opener
 * @pctx: platform context of the new kbase context
 */
void gpex_pred_ctx_init(struct platform_context *pctx);

/**
 * gpex_pred_ctx_term() - unregister a context
 * @pctx: platform context of the dying kbase context
 */
void gpex_pred_ctx_term(struct platform_context *pctx);

/**
 * gpex_pred_job_done() - weigh a finished atom for its context
 * @pctx: platform context of the atom's kbase context
 * @ns_spent: atom time in nanoseconds, only used as a share weight
 *
 * The weights split the busy time of the GPU between the contexts, they
 * are never summed into a demand.
 *
 * Context: hwaccess_lock held, interrupts disabled.
 */
void gpex_pred_job_done(struct platform_context *pctx, u64 ns_spent);

/**
 * gpex_pred_busy() - account one pm metrics interval
 * @gpu_active: a job was on a slot for the whole interval
 * @ns: length of the interval in nanoseconds
 *
 * Active intervals do not overlap, so their sum is the time the GPU was
 * really busy. It is turned into kilocycles at the current clock.
 *
 * Context: pm metrics lock held, interrupts disabled.
 */
void gpex_pred_busy(bool gpu_active, u64 ns);

/**
 * gpex_pred_frame_end() - the out fence of a frame of this context fired
 * @pctx: platform context of the frame's kbase context
 *
 * Context: process context, no hwaccess_lock.
 */
void gpex_pred_frame_end(struct platform_context *pctx);
#else
static inline int gpex_pred_init(void)
{
	return 0;
}

static inline void gpex_pred_term(void)
{
}

static inline void gpex_pred_ctx_init(struct platform_context *pctx)
{
}

static inline void gpex_pred_ctx_term(struct platform_context *pctx)
{
}

static inline void gpex_pred_job_done(struct platform_context *pctx, u64 ns_spent)
{
}

static inline void gpex_pred_busy(bool gpu_active, u64 ns)
{
}

static inline void gpex_pred_frame_end(struct platform_context *pctx)
{
}
#endif

#endif /* _MALI_EXYNOS_PRED_H_ */
