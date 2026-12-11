"""Copies missing blobs of an image from Docker Hub to a GitLab registry with chunked uploads (OCI distribution
spec: POST, PATCH per chunk, PUT ?digest=), getting a fresh registry token for every chunk so that long uploads on a
slow link do not outlive the token. Then pushes the manifest. Credentials come from docker credential helpers /
the config in $DOCKER_CONFIG (never printed).

    python chunked_push.py <src repo:tag on docker hub> <dst registry.gitlab.com/path:tag>
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse

import requests

CHUNK = 64 * 1024 * 1024


def docker_creds(host):
    cfg = json.load(open(os.path.join(os.environ.get('DOCKER_CONFIG', os.path.expanduser('~/.docker')),
                                      'config.json')))
    helper = (cfg.get('credHelpers') or {}).get(host)
    if helper:
        out = subprocess.run(['docker-credential-' + helper, 'get'], input=host.encode(), capture_output=True,
                             check=True).stdout
        d = json.loads(out)
        return d['Username'], d['Secret']
    for k, v in (cfg.get('auths') or {}).items():
        if host in k and v.get('auth'):
            u, p = base64.b64decode(v['auth']).decode().split(':', 1)
            return u, p
    raise SystemExit('no credentials for ' + host)


class Registry:
    def __init__(self, host, repo, creds, realm, service, actions):
        self.host, self.repo, self.creds, self.realm, self.service, self.actions = host, repo, creds, realm, service, actions
        self.s = requests.Session()

    def token(self):
        r = self.s.get(self.realm, params={'service': self.service, 'scope': 'repository:%s:%s' % (self.repo,
                                                                                               self.actions)},
                       auth=self.creds, timeout=60)
        r.raise_for_status()
        j = r.json()
        return j.get('token') or j.get('access_token')

    def url(self, path):
        return 'https://%s/v2/%s/%s' % (self.host, self.repo, path)

    def req(self, method, url, headers=None, **kw):
        h = {'Authorization': 'Bearer ' + self.token()}
        h.update(headers or {})
        return self.s.request(method, url, headers=h, timeout=600, **kw)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    src_repo, src_tag = src.rsplit(':', 1)
    dst_host, dst_path = dst.split('/', 1)
    dst_repo, dst_tag = dst_path.rsplit(':', 1)
    hub = Registry('registry-1.docker.io', src_repo, docker_creds('https://index.docker.io/v1/'),
                   'https://auth.docker.io/token', 'registry.docker.io', 'pull')
    gl = Registry(dst_host, dst_repo, docker_creds(dst_host), 'https://gitlab.com/jwt/auth', 'container_registry',
                  'push,pull')
    accept = 'application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json'
    r = hub.req('GET', hub.url('manifests/' + src_tag), headers={'Accept': accept})
    r.raise_for_status()
    manifest, mtype = r.content, r.headers['Content-Type']
    m = json.loads(manifest)
    blobs = [m['config']] + m['layers']
    for i, b in enumerate(blobs):
        d, size = b['digest'], b['size']
        if gl.req('HEAD', gl.url('blobs/' + d)).status_code == 200:
            continue
        t0 = time.time()
        loc = gl.req('POST', gl.url('blobs/uploads/'))
        loc.raise_for_status()
        loc = urllib.parse.urljoin(gl.url(''), loc.headers['Location'])
        src_r = hub.req('GET', hub.url('blobs/' + d), stream=True)
        src_r.raise_for_status()
        h, off = hashlib.sha256(), 0
        it = src_r.iter_content(1024 * 1024)
        buf = b''
        done = False
        while not done:
            while len(buf) < CHUNK:
                try:
                    buf += next(it)
                except StopIteration:
                    done = True
                    break
            chunk, buf = buf[:CHUNK], buf[CHUNK:]
            if not chunk:
                break
            r = None
            for attempt in range(20):
                try:
                    r = gl.req('PATCH', loc, data=chunk, headers={
                        'Content-Type': 'application/octet-stream',
                        'Content-Range': '%d-%d' % (off, off + len(chunk) - 1), 'Content-Length': str(len(chunk))})
                    if r.status_code in (202, 204):
                        break
                    print('  PATCH %d attempt %d: %s %s' % (off, attempt, r.status_code, r.text[:200]), flush=True)
                except requests.RequestException as e:
                    print('  PATCH %d attempt %d: %s' % (off, attempt, type(e).__name__), flush=True)
                time.sleep(10)
                # where is the upload now? the chunk may have been stored before the connection dropped
                try:
                    st = gl.req('GET', loc)
                    if st.status_code == 204:
                        loc = urllib.parse.urljoin(gl.url(''), st.headers.get('Location', loc))
                        end = int(st.headers.get('Range', '0--1').split('-')[1]) + 1
                        if end == off + len(chunk):
                            r = st
                            break
                        if end != off:
                            raise SystemExit('registry has %d bytes, expected %d: restart this blob' % (end, off))
                except requests.RequestException:
                    pass
            else:
                raise SystemExit('upload failed for ' + d)
            loc = urllib.parse.urljoin(gl.url(''), r.headers['Location'])
            h.update(chunk)
            off += len(chunk)
            if not done and len(buf) == 0 and off >= size:
                break
            print('  %s %5.1f%% %.1f MB/s' % (d[7:19], 100.0 * off / size, off / 1e6 / (time.time() - t0)),
                  flush=True)
        assert 'sha256:' + h.hexdigest() == d and off == size, 'digest/size mismatch for ' + d
        sep = '&' if '?' in loc else '?'
        r = gl.req('PUT', loc + sep + 'digest=' + urllib.parse.quote(d), headers={'Content-Length': '0'})
        r.raise_for_status()
        print('[%d/%d] %s %.0f MB in %.0f s' % (i + 1, len(blobs), d[7:19], size / 1e6, time.time() - t0), flush=True)
    r = gl.req('PUT', gl.url('manifests/' + dst_tag), data=manifest, headers={'Content-Type': mtype})
    r.raise_for_status()
    print('manifest pushed:', r.headers.get('Docker-Content-Digest'))


if __name__ == '__main__':
    main()
