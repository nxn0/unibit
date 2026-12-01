/* net/tls.h - minimal TLS 1.3 client (RFC 8446)
 *
 *   key exchange  X25519
 *   AEADs         TLS_CHACHA20_POLY1305_SHA256, TLS_AES_128_GCM_SHA256
 *   extensions    SNI, ALPN http/1.1, supported_versions, key_share
 *
 * The server certificate chain is NOT validated (there is no CA store in the
 * unikernel): connections are encrypted and integrity-protected, but not
 * authenticated, so an active man-in-the-middle could impersonate a site.
 * tls_conn_t::cert_sha256 exposes the leaf certificate fingerprint. */
#ifndef UNIBIT_TLS_H
#define UNIBIT_TLS_H

#include "crypto.h"
#include "netapi.h"

#define TLS_MAX_RECORD (16384 + 256)

typedef struct {
    net_conn *tcp;
    aead_ctx rd, wr;
    uint8_t rd_iv[12], wr_iv[12];
    uint64_t rd_seq, wr_seq;
    uint8_t rd_secret[32], wr_secret[32];   /* application traffic secrets */
    int closed;                             /* close_notify received */
    uint16_t suite;
    uint8_t cert_sha256[32];
    /* decrypted application data not yet returned */
    uint8_t pt[TLS_MAX_RECORD];
    size_t pt_off, pt_len;
    uint8_t rec[TLS_MAX_RECORD + 5];     /* incoming record */
    uint8_t wrec[16384 + 5 + 1 + 16];    /* outgoing record */
    char err[96];
} tls_conn_t;

int  tls_connect(tls_conn_t *t, net_conn *tcp, const char *host, int timeout_ms);
int  tls_send(tls_conn_t *t, const void *p, size_t n);
int  tls_recv(tls_conn_t *t, void *p, size_t n, int timeout_ms);   /* >0, 0 EOF, <0 */
void tls_close(tls_conn_t *t);      /* sends close_notify; does not close tcp */
const char *tls_suite_name(uint16_t s);

#endif
