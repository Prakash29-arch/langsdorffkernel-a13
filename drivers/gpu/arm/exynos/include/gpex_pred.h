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
	atomic64_t kcyc;
	u64 last_ns;
	u32 demand_mhz;
	u32 uid;
	u16 frames;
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
 * gpex_pred_job_done() - charge a finished atom to its context
 * @pctx: platform context of the atom's kbase context
 * @ns_spent: atom execution time in nanoseconds
 *
 * Context: hwaccess_lock held, interrupts disabled.
 */
void gpex_pred_job_done(struct platform_context *pctx, u64 ns_spent);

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

static inline void gpex_pred_frame_end(struct platform_context *pctx)
{
}
#endif

#endif /* _MALI_EXYNOS_PRED_H_ */
