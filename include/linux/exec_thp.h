/* SPDX-License-Identifier: GPL-2.0 */
#ifndef _LINUX_EXEC_THP_H
#define _LINUX_EXEC_THP_H

#include <linux/compiler.h>
#include <linux/gfp.h>
#include <linux/types.h>

struct file;
struct vm_area_struct;

#ifdef CONFIG_EXEC_THP

extern bool exec_thp_on;

static inline bool exec_thp_enabled(void)
{
	return READ_ONCE(exec_thp_on);
}

bool exec_thp_vma_ok(struct vm_area_struct *vma, unsigned long vm_flags);
void exec_thp_vma_mapped(struct vm_area_struct *vma);
unsigned long exec_thp_align_area(struct file *file, unsigned long addr,
				  unsigned long len, unsigned long prot,
				  unsigned long flags);
bool exec_thp_chunk_wanted(struct vm_area_struct *vma, unsigned long haddr,
			   unsigned int *max_none);
void exec_thp_chunk_done(struct file *file, unsigned long pgoff,
			 bool collapsed);
unsigned int exec_thp_scan_budget(void);
bool exec_thp_should_abort(void);
void exec_thp_pass_done(unsigned int progress, u64 runtime_ns);
unsigned int exec_thp_sleep_ms(void);
gfp_t exec_thp_gfp(void);
void exec_thp_alloc_failed(void);
void exec_thp_screen(int blank, bool early);

#else

static inline bool exec_thp_enabled(void)
{
	return false;
}

static inline bool exec_thp_vma_ok(struct vm_area_struct *vma,
				   unsigned long vm_flags)
{
	return false;
}

static inline void exec_thp_vma_mapped(struct vm_area_struct *vma)
{
}

static inline unsigned long exec_thp_align_area(struct file *file,
						unsigned long addr,
						unsigned long len,
						unsigned long prot,
						unsigned long flags)
{
	return addr;
}

static inline bool exec_thp_chunk_wanted(struct vm_area_struct *vma,
					 unsigned long haddr,
					 unsigned int *max_none)
{
	return true;
}

static inline void exec_thp_chunk_done(struct file *file, unsigned long pgoff,
				       bool collapsed)
{
}

static inline unsigned int exec_thp_scan_budget(void)
{
	return 0;
}

static inline bool exec_thp_should_abort(void)
{
	return false;
}

static inline void exec_thp_pass_done(unsigned int progress, u64 runtime_ns)
{
}

static inline unsigned int exec_thp_sleep_ms(void)
{
	return 10000;
}

static inline gfp_t exec_thp_gfp(void)
{
	return GFP_TRANSHUGE_LIGHT;
}

static inline void exec_thp_alloc_failed(void)
{
}

static inline void exec_thp_screen(int blank, bool early)
{
}

#endif /* CONFIG_EXEC_THP */

#endif /* _LINUX_EXEC_THP_H */
