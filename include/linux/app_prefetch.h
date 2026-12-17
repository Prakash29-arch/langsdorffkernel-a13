/* SPDX-License-Identifier: GPL-2.0 */
#ifndef _LINUX_APP_PREFETCH_H
#define _LINUX_APP_PREFETCH_H

#include <linux/compiler.h>

struct inode;

#ifdef CONFIG_APP_LAUNCH_PREFETCH
extern unsigned int app_prefetch_rec_uid;

void __app_prefetch_record(struct inode *inode, unsigned long index,
			   unsigned long nr);
void app_prefetch_uid_changed(void);

static inline void app_prefetch_record(struct inode *inode,
				       unsigned long index, unsigned long nr)
{
	if (unlikely(READ_ONCE(app_prefetch_rec_uid)))
		__app_prefetch_record(inode, index, nr);
}
#else
static inline void app_prefetch_record(struct inode *inode,
				       unsigned long index, unsigned long nr)
{
}

static inline void app_prefetch_uid_changed(void)
{
}
#endif

#endif /* _LINUX_APP_PREFETCH_H */
