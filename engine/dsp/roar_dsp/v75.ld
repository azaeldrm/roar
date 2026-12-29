/* SPDX-License-Identifier: MIT
 * Hexagon CDSP linker script (based on oxstack/oxe npu/oxn/dsp/open_abi/v73.ld @ fd0f0088, MIT).
 * The CDSP ELF loader requires 4 KiB pages and loadable segments whose file offset equals vaddr.
 */
PHDRS {
    rx PT_LOAD FILEHDR PHDRS FLAGS(5);
    rw PT_LOAD FLAGS(6);
    dynamic PT_DYNAMIC FLAGS(6);
}

SECTIONS {
    . = SIZEOF_HEADERS;
    .dynsym : { *(.dynsym) } :rx
    .dynstr : { *(.dynstr) }
    .hash : { *(.hash) }
    .rela.dyn : { *(.rela.dyn) }
    .rela.plt : { *(.rela.plt) }
    .plt : { *(.plt) }
    .text : { *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    . = ALIGN(4096);
    .dynamic : { *(.dynamic) } :rw :dynamic
    .got : { *(.got) } :rw
    .got.plt : { *(.got.plt) }
    .data : { *(.data .data.*) }
    .bss : { *(.bss .bss.* COMMON) }
}
