#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kahan.h"
#include "scanner.h"

#define PLB_SUFFIX ".plb"

typedef struct {
    int json;
    int first;
    uint64_t batch_files;
    uint64_t polyline_count;
    uint64_t total_valid_segments;
    uint64_t total_invalid_points;
    uint64_t non_finite_tails;
    Kahan length_acc;
} EmitCtx;

static void json_escape(FILE *out, const char *s)
{
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':
            fputs("\\\"", out);
            break;
        case '\\':
            fputs("\\\\", out);
            break;
        case '\n':
            fputs("\\n", out);
            break;
        case '\r':
            fputs("\\r", out);
            break;
        case '\t':
            fputs("\\t", out);
            break;
        default:
            if (*p < 0x20)
                fprintf(out, "\\u%04x", *p);
            else
                fputc(*p, out);
        }
    }
    fputc('"', out);
}

static void print_optional_index(int64_t v)
{
    if (v < 0)
        fputs("null", stdout);
    else
        printf("%lld", (long long)v);
}

static int emit_record(const PolyStats *st, void *arg)
{
    EmitCtx *c = (EmitCtx *)arg;
    c->polyline_count++;
    c->total_valid_segments += st->valid_segments;
    c->total_invalid_points += st->invalid_points;
    kahan_add(&c->length_acc, st->total_length);
    if (st->tail == PLB_TAIL_NON_FINITE)
        c->non_finite_tails++;

    if (c->json) {
        if (!c->first)
            fputc(',', stdout);
        c->first = 0;

        printf("{\"id\":%llu,\"point_count\":%llu,\"total_length\":%.17g,"
               "\"valid_segments\":%llu,\"invalid_points\":%llu,"
               "\"first_invalid\":",
               (unsigned long long)st->id,
               (unsigned long long)st->point_count,
               st->total_length,
               (unsigned long long)st->valid_segments,
               (unsigned long long)st->invalid_points);
        print_optional_index(st->first_invalid);
        fputs(",\"last_invalid\":", stdout);
        print_optional_index(st->last_invalid);
        printf(",\"tail\":\"%s\"}", tail_name(st->tail));
    } else {
        printf("polyline %llu: length=%.17g valid_segments=%llu "
               "invalid_points=%llu first_invalid=",
               (unsigned long long)st->id, st->total_length,
               (unsigned long long)st->valid_segments,
               (unsigned long long)st->invalid_points);
        print_optional_index(st->first_invalid);
        fputs(" last_invalid=", stdout);
        print_optional_index(st->last_invalid);
        printf(" tail=%s\n", tail_name(st->tail));
    }
    return ferror(stdout) ? -1 : 0;
}

static int name_cmp(const void *a, const void *b)
{
    const char *const *sa = a;
    const char *const *sb = b;
    return strcmp(*sa, *sb);
}

static int has_suffix(const char *name, const char *suffix)
{
    size_t ln = strlen(name);
    size_t ls = strlen(suffix);
    return ln >= ls && strcmp(name + ln - ls, suffix) == 0;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    int json = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--text") == 0) {
            json = 0;
        } else if (strcmp(argv[i], "--json") == 0) {
            json = 1;
        } else if (argv[i][0] != '-') {
            dir = argv[i];
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        }
    }

    DIR *d = opendir(dir);
    if (!d) {
        fprintf(stderr, "cannot open directory: %s\n", dir);
        return 2;
    }

    char **names = NULL;
    size_t count = 0;
    size_t cap = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (ent->d_name[0] == '.')
            continue;
        if (!has_suffix(ent->d_name, PLB_SUFFIX))
            continue;
        if (count == cap) {
            cap = cap ? cap * 2 : 16;
            char **grown = realloc(names, cap * sizeof(*names));
            if (!grown) {
                closedir(d);
                return 2;
            }
            names = grown;
        }
        names[count] = strdup(ent->d_name);
        if (!names[count]) {
            closedir(d);
            return 2;
        }
        count++;
    }
    closedir(d);
    if (count > 0)
        qsort(names, count, sizeof(*names), name_cmp);

    EmitCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.json = json;
    ctx.first = 1;
    kahan_init(&ctx.length_acc);

    if (json) {
        fputs("{\"directory\":", stdout);
        json_escape(stdout, dir);
        fputs(",\"polylines\":[", stdout);
    }

    for (size_t i = 0; i < count; i++) {
        size_t need = strlen(dir) + strlen(names[i]) + 2;
        char *path = malloc(need);
        if (!path)
            return 2;
        snprintf(path, need, "%s/%s", dir, names[i]);

        ctx.batch_files++;
        if (scan_file(path, emit_record, &ctx) != 0) {
            fprintf(stderr, "failed to scan: %s\n", path);
            free(path);
            return 1;
        }
        free(path);
    }

    if (json) {
        printf("],\"batch_files\":%llu,\"polyline_count\":%llu,"
               "\"total_length_aggregate\":%.17g,"
               "\"valid_segments\":%llu,\"invalid_points\":%llu,"
               "\"non_finite_tails\":%llu}\n",
               (unsigned long long)ctx.batch_files,
               (unsigned long long)ctx.polyline_count,
               ctx.length_acc.sum,
               (unsigned long long)ctx.total_valid_segments,
               (unsigned long long)ctx.total_invalid_points,
               (unsigned long long)ctx.non_finite_tails);
    } else {
        printf("batches=%llu polylines=%llu total_length=%.17g "
               "valid_segments=%llu invalid_points=%llu "
               "non_finite_tails=%llu\n",
               (unsigned long long)ctx.batch_files,
               (unsigned long long)ctx.polyline_count,
               ctx.length_acc.sum,
               (unsigned long long)ctx.total_valid_segments,
               (unsigned long long)ctx.total_invalid_points,
               (unsigned long long)ctx.non_finite_tails);
    }

    for (size_t i = 0; i < count; i++)
        free(names[i]);
    free(names);
    return ferror(stdout) ? 1 : 0;
}
