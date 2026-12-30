/* SPDX-License-Identifier: GPL-2.0 */
/*
 * dmabuf_holder -- what the kernel module and a program that uses it share.
 *
 * It takes a dma-buf fd and runs dma_buf_get, dma_buf_attach and
 * dma_buf_map_attachment on it, so that the NVIDIA driver programs the BAR1
 * pages of the buffer in nv_dma_buf_map() (kernel-open/nvidia/nv-dmabuf.c:1066).
 * The attachment is held until it is released, or until the file descriptor of
 * the character device is closed.
 */

#ifndef _DMABUF_HOLDER_H_
#define _DMABUF_HOLDER_H_

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/ioctl.h>
#else
#include <linux/types.h>
#include <sys/ioctl.h>
#endif

#define DMABUF_HOLDER_DEVICE_NAME "dmabuf_holder"
#define DMABUF_HOLDER_DEVICE_PATH "/dev/" DMABUF_HOLDER_DEVICE_NAME

/*
 * Flags for struct dmabuf_holder_hold.flags
 *
 * DMABUF_HOLDER_F_BDF_VALID has to be set. The module needs a real PCI device,
 * because nv_dma_buf_attach() calls to_pci_dev(attachment->dev) without any
 * check (nv-dmabuf.c:1018, :1033, :1034) and nv_dma_map_peer() does the same
 * (nv-dma.c:749). A dummy device that is not embedded in a struct pci_dev would
 * make them read outside of the object. So there is no dummy mode on purpose.
 */
#define DMABUF_HOLDER_F_BDF_VALID   (1u << 0)

/* One entry of the sg table that is handed back. */
struct dmabuf_holder_sg_entry {
	__u64 dma_address;	/* sg_dma_address() */
	__u64 dma_len;		/* sg_dma_len()     */
};

struct dmabuf_holder_hold {
	/* in */
	__s32 dmabuf_fd;	/* the dma-buf fd to hold                      */
	__u32 flags;		/* DMABUF_HOLDER_F_*                           */
	__u32 pci_domain;	/* PCI address of the device that attaches     */
	__u8  pci_bus;
	__u8  pci_slot;
	__u8  pci_func;
	__u8  reserved0;
	__u32 max_entries;	/* room in the buffer behind 'entries'         */
	__u32 reserved1;
	__u64 entries;		/* user address: dmabuf_holder_sg_entry[]      */

	/* out */
	__u32 handle;		/* names the attachment for RELEASE            */
	__u32 nents;		/* how many sg entries there are               */
	__u64 dmabuf_size;	/* size of the dma-buf in bytes                */
	__u64 total_len;	/* sum of all sg_dma_len()                     */
};

struct dmabuf_holder_release {
	__u32 handle;
	__u32 reserved;
};

#define DMABUF_HOLDER_IOC_MAGIC 0xDB

/* HOLD: dma_buf_get + dma_buf_attach + dma_buf_map_attachment */
#define DMABUF_HOLDER_IOC_HOLD \
	_IOWR(DMABUF_HOLDER_IOC_MAGIC, 1, struct dmabuf_holder_hold)

/* RELEASE: dma_buf_unmap_attachment + dma_buf_detach + dma_buf_put */
#define DMABUF_HOLDER_IOC_RELEASE \
	_IOW(DMABUF_HOLDER_IOC_MAGIC, 2, struct dmabuf_holder_release)

#endif /* _DMABUF_HOLDER_H_ */
