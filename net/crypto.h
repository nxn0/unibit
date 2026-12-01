/* net/crypto.h - the primitives a TLS 1.3 client needs, in portable C:
 * SHA-256 / HMAC / HKDF, X25519, ChaCha20-Poly1305 (RFC 8439) and
 * AES-128-GCM.  No heap, no libc; checked against RFC test vectors by
 * crypto_selftest() (run at boot and by the host harness). */
#ifndef UNIBIT_CRYPTO_H
#define UNIBIT_CRYPTO_H

#include <stddef.h>
#include <stdint.h>

/* ---- SHA-256 ---- */
typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    uint32_t nbuf;
} sha256_ctx;

void sha256_init(sha256_ctx *c);
void sha256_update(sha256_ctx *c, const void *p, size_t n);
void sha256_final(sha256_ctx *c, uint8_t out[32]);
void sha256(const void *p, size_t n, uint8_t out[32]);

void hmac_sha256(const uint8_t *key, size_t klen, const void *msg, size_t n, uint8_t out[32]);
void hkdf_extract(const uint8_t *salt, size_t slen, const uint8_t *ikm, size_t ilen, uint8_t prk[32]);
/* TLS 1.3 HKDF-Expand-Label(secret, "tls13 " + label, context, len), len <= 255 */
void hkdf_expand_label(const uint8_t secret[32], const char *label, const uint8_t *ctx,
                       size_t clen, uint8_t *out, size_t len);

/* ---- X25519 ---- */
void x25519(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]);
void x25519_base(uint8_t out[32], const uint8_t scalar[32]);

/* ---- AEADs: 12-byte nonce, 16-byte tag appended to the ciphertext ---- */
typedef enum { AEAD_CHACHA20_POLY1305 = 1, AEAD_AES128_GCM = 2 } aead_alg_t;

typedef struct {
    aead_alg_t alg;
    uint8_t key[32];
    uint32_t rk[44];        /* AES-128 round keys */
    uint8_t h[16];          /* GHASH key */
} aead_ctx;

int  aead_init(aead_ctx *a, aead_alg_t alg, const uint8_t *key);   /* key 32 or 16 bytes */
/* out = ciphertext || tag (n + 16 bytes); in and out may alias */
void aead_seal(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *aad, size_t alen,
               const uint8_t *in, size_t n, uint8_t *out);
/* in = ciphertext || tag (n + 16 bytes); returns 0 if authentic */
int  aead_open(const aead_ctx *a, const uint8_t nonce[12], const uint8_t *aad, size_t alen,
               const uint8_t *in, size_t n, uint8_t *out);

int  crypto_selftest(void);     /* number of failed known-answer tests */

#endif
