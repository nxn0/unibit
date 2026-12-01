/* scripts/host/net_host.c - net/netapi.h on Linux sockets, so TLS / HTTP /
 * the web tool run natively in the host harness (same code as the kernel). */
#define _GNU_SOURCE
#include <errno.h>
#include <netdb.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>

#include "../../net/netapi.h"
#include "../../kernel/lib.h"

struct net_conn {
    int fd;
};

int netp_connect(const char *host, uint16_t port, int timeout_ms, net_conn **out)
{
    struct addrinfo hints = { 0 }, *res;
    char ps[8];
    snprintf(ps, sizeof(ps), "%u", port);
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, ps, &hints, &res))
        return NET_ERR_DNS;
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    int rc = connect(fd, res->ai_addr, res->ai_addrlen);
    freeaddrinfo(res);
    if (rc && errno != EINPROGRESS) {
        close(fd);
        return NET_ERR_CONNECT;
    }
    struct pollfd p = { fd, POLLOUT, 0 };
    if (poll(&p, 1, timeout_ms) <= 0) {
        close(fd);
        return NET_ERR_TIMEOUT;
    }
    int err = 0;
    socklen_t el = sizeof(err);
    getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &el);
    if (err) {
        close(fd);
        return NET_ERR_CONNECT;
    }
    net_conn *c = malloc(sizeof(*c));
    c->fd = fd;
    *out = c;
    return 0;
}

int netp_send(net_conn *c, const void *p, size_t n)
{
    const char *b = p;
    while (n) {
        ssize_t k = send(c->fd, b, n, MSG_NOSIGNAL);
        if (k < 0) {
            if (errno == EAGAIN) {
                struct pollfd pf = { c->fd, POLLOUT, 0 };
                poll(&pf, 1, 1000);
                continue;
            }
            return NET_ERR_RESET;
        }
        b += k;
        n -= (size_t)k;
    }
    return 0;
}

int netp_recv(net_conn *c, void *p, size_t n, int timeout_ms)
{
    struct pollfd pf = { c->fd, POLLIN, 0 };
    int r = poll(&pf, 1, timeout_ms);
    if (r == 0)
        return NET_ERR_TIMEOUT;
    ssize_t k = recv(c->fd, p, n, 0);
    if (k < 0)
        return errno == EAGAIN ? NET_ERR_TIMEOUT : NET_ERR_RESET;
    return (int)k;
}

void netp_close(net_conn *c)
{
    if (!c)
        return;
    close(c->fd);
    free(c);
}

uint64_t netp_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
}

void netp_random(void *p, size_t n)
{
    if (getrandom(p, n, 0) != (ssize_t)n)
        abort();
}

int netp_cancelled(void) { return 0; }
void netp_cancel_reset(void) {}

void netp_log(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
}
