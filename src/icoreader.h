#ifndef ICOREADER_H
#define ICOREADER_H

#include <stdint.h>
#include <stddef.h>

#define ICO_MAX_ERRORS 8
#define ICO_CODE_LEN 24
#define ICO_MSG_LEN 96
#define ICO_BUF_LEN 8192

typedef struct {
    uint64_t position;
    char code[ICO_CODE_LEN];
    char message[ICO_MSG_LEN];
} IcoError;

typedef struct {
    uint16_t type_raw;      /* 1 = ICO, 2 = CUR */
    uint16_t count;         /* declared directory entry count */
    uint64_t file_size;
    int header_truncated;   /* file smaller than 6-byte header */
    IcoError errors[ICO_MAX_ERRORS];
    int n_errors;
} IcoHeader;

enum {
    ICO_IMG_NONE = 0,       /* not probed (range invalid or empty) */
    ICO_IMG_PNG = 1,
    ICO_IMG_BMP = 2,
    ICO_IMG_UNKNOWN = 3
};

typedef struct {
    uint32_t index;
    uint8_t width_raw;      /* 0 encodes 256 */
    uint8_t height_raw;     /* 0 encodes 256 */
    uint8_t color_count;
    uint8_t reserved;
    uint16_t planes_or_hotspot_x;   /* ICO: planes,  CUR: hotspot x */
    uint16_t bitcount_or_hotspot_y; /* ICO: bit count, CUR: hotspot y */
    uint32_t size;          /* declared image data size in bytes */
    uint32_t offset;        /* declared image data offset */
    int image_type;         /* ICO_IMG_* */
    int has_bit_depth;
    uint32_t bit_depth;     /* bits per pixel from embedded image header */
    int has_image_dims;
    uint32_t image_width;   /* width from embedded image header */
    uint32_t image_height;  /* height from embedded image header (DIB halved) */
    IcoError errors[ICO_MAX_ERRORS];
    int n_errors;
} IcoEntry;

typedef struct {
    int fd;
    uint64_t file_size;
    uint8_t buf[ICO_BUF_LEN];
} IcoReader;

int ico_open(IcoReader *r, const char *path);
void ico_close(IcoReader *r);
void ico_read_header(IcoReader *r, IcoHeader *h);
void ico_read_entry(IcoReader *r, uint32_t index, IcoEntry *e);

#endif
