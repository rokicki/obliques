// wing3check: verify the 3-cycle wing method (certsolve's default wing method): every wing orbit is solved by one shared
// parity fix plus at most 12 three-cycles, so a wing orbit costs at most 5 + 12 L moves, plus 4 once, where L
// is the longest 3-cycle line.
//
// Input: a file with one solving sequence per line ('#' lines ignored), one line for each 3-cycle of the 24
// wings of the orbit (certificate/wing/cycles.txt).  Moves are outer faces and depth-2 slices on the
// 6x6x6 reference; depth 2 stands for the wing orbit's slice depth.  Wings are named as in wingcheck
// (certcube.h's wingFacelets).  This program uses nothing from the solver (certcube.h only).  It checks:
//   1. every line: legal moves of depth 1 or 2; it moves exactly three wings of the orbit (a 3-cycle); side
//      effects on every N in 6..MAXN and every wing depth d in 2..N/2 (depth 2 of the line turned into d):
//      every centre facelet keeps its colour, every corner, middle edge and other-depth wing facelet stays
//      in place, and the depth-d wings move exactly as on the 6x6x6 reference;
//   2. coverage: the lines give all 24*23*22/3 = 4048 three-cycles;
//   3. peeling: for every cycle type of an even permutation of 24 wings, some 3-cycle lowers
//      need = (24 - number of odd-length cycles) / 2 by exactly one, and need is at most 12.  need is 0 only
//      for the identity and a class function, and the 3-cycles form whole conjugacy classes, so this shows
//      any even wing permutation is solved by at most need <= 12 lines;
//   4. the parity fix  S D2 S D2 S D2 S D2 S, S = a clockwise quarter turn dF of the slice of every orbit d
//      in X: on every N in 4..MAXPAR and every non-empty set X of wing depths (2..N/2, not the middle layer),
//      every centre facelet keeps its colour, corners and middle edges stay, the wing orbits outside X stay,
//      and every orbit in X gets an odd permutation.  It is 4 + 5|X| moves.
//
// --relative (certificate/wing/relcycles.txt; certsolve's default wing method): the wings are solved relative to the
// frame of corners, midges and the other wing orbits, which only outer turns move.  For a line with wing permutation
// W and outer-turn permutation G (the line with its slice turns deleted), its relative effect is R = G^-1 W.  Check 1
// then requires, in place of "stays in place", that every corner, middle edge and other-depth wing facelet ends
// where the outer turns alone take it (the frame), and the 3-cycle of checks 1-3 is R.  Argument: outer turns move
// the frame as a legal 3x3x3 position and never take a centre off its face, so after each orbit is solved relative to
// the frame (at a drifted frame F a line with relative effect R acts as F^-1 R F, again a 3-cycle, so all 4048 are
// still available), one 3x3x3 solve of the frame (at most 20 face turns, God's number) solves corners, midges and
// every wing orbit at once.  On even n the frame's edges are virtual and start with the corners' permutation parity.
//
// --cores (certificate/wing/relcores.txt, implies --relative): extra lines that certsolve may play when they remove more
// need per move; they carry no part of the bound.  Only check 1's side effects are run, on each line as given (the
// conditions are invariant under the 48 cube symmetries and inversion, under which certsolve expands the lines), and
// each line's relative effect must be an even permutation that moves wings.
//
//   wing3check FILE [--relative | --cores] [--maxn N (default 12, checks 1)] [--maxpar N (default 20, check 4)]
#include "certcube.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <set>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// facelet classes on an N cube: 0 centre, 1 corner/middle edge, 2 + d for a wing facelet of depth d
static std::vector<int> classes(const cc::Cube &C) {
  const int N = C.N, M = N - 1, F = C.pos.size();
  std::vector<int> k(F, 1);
  for (int f = 0; f < 6; f++)
    for (int r = 0; r < N; r++)
      for (int c = 0; c < N; c++) {
        const int i = C.index(f, r, c);
        if (r > 0 && r < M && c > 0 && c < M) { k[i] = 0; continue; }
        const bool er = r == 0 || r == M, ec = c == 0 || c == M;
        if (er && ec) continue;
        const int along = er ? c : r, d = std::min(along, M - along) + 1;
        if (!(N % 2 == 1 && along == M / 2)) k[i] = 2 + d;
      }
  return k;
}

// play a sequence on a content array (a[j] = original facelet now at j)
static void play(const cc::Cube &C, const std::vector<cc::Mv> &mv, std::vector<int> &a) {
  std::vector<int> tmp;
  for (auto &m : mv) C.apply(a, m, tmp);
}

struct Run {
  int N, d;
  cc::Cube C;
  std::vector<int> cls, wf, wingAt;
  Run(int n, int dd) : N(n), d(dd), C(n) {
    cls = classes(C);
    wf = cc::wingFacelets(C, d);
    wingAt.assign(C.pos.size(), -1);
    for (int k = 0; k < 24; k++) wingAt[wf[k]] = k;
  }
  // ref: the reference wing permutation W (dst form); relative: frame facelets must follow the outer turns alone
  bool check(const std::vector<cc::Mv> &mv, const int *ref, bool relative) const {
    std::vector<cc::Mv> m2 = mv, outer;
    for (auto &m : m2) if (m.depth == 2) m.depth = d;
    for (auto &m : m2) if (m.depth == 1) outer.push_back(m);
    std::vector<int> a(C.pos.size()), g(C.pos.size());
    for (size_t i = 0; i < a.size(); i++) a[i] = g[i] = i;
    play(C, m2, a);
    if (relative) play(C, outer, g);
    for (size_t j = 0; j < a.size(); j++) {
      if (cls[j] == 0) { if (C.faceOf[a[j]] != C.faceOf[j]) return false; }
      else if (cls[j] != 2 + d) { if (a[j] != g[j]) return false; }
    }
    for (int k = 0; k < 24; k++) if (wingAt[a[wf[ref[k]]]] != k) return false;
    return true;
  }
};

static int need(const int *p) {
  bool seen[24] = {};
  int odd = 0;
  for (int k = 0; k < 24; k++)
    if (!seen[k]) { int len = 0; for (int j = k; !seen[j]; j = p[j]) seen[j] = true, len++; odd += len & 1; }
  return (24 - odd) / 2;
}

static void partitions(int left, int maxPart, std::vector<int> &cur, std::vector<std::vector<int>> &out) {
  if (left == 0) { out.push_back(cur); return; }
  for (int p = std::min(left, maxPart); p >= 1; p--) { cur.push_back(p); partitions(left - p, p, cur, out); cur.pop_back(); }
}

int main(int argc, char **argv) {
  printf("#");
  for (int i = 0; i < argc; i++) printf(" %s", argv[i]);
  printf("\n");
  int maxN = 12, maxPar = 20;
  bool relative = false, coresOnly = false;
  std::string path;
  for (int i = 1; i < argc; i++) {
    std::string o = argv[i];
    if (o == "--maxn" && i + 1 < argc) maxN = atoi(argv[++i]);
    else if (o == "--maxpar" && i + 1 < argc) maxPar = atoi(argv[++i]);
    else if (o == "--relative") relative = true;
    else if (o == "--cores") relative = coresOnly = true;
    else if (o[0] == '-') { fprintf(stderr, "unknown option %s\n", o.c_str()); return 1; }
    else if (path.empty()) path = o;
    else { fprintf(stderr, "one file only\n"); return 1; }
  }
  if (path.empty()) { fprintf(stderr, "usage: wing3check FILE [--relative] [--maxn N] [--maxpar N]\n"); return 1; }
  if (maxN < 6) { fprintf(stderr, "--maxn must be at least 6\n"); return 1; }
  const double t0 = now();
  bool ok = true;

  // reference wing moves (dst form) on the 6x6x6, depth 2
  cc::Cube C6(6);
  const auto wf6 = cc::wingFacelets(C6, 2);
  std::vector<int> in6(C6.pos.size(), -1);
  for (int k = 0; k < 24; k++) in6[wf6[k]] = k;
  int mw[6][3][4][24];
  for (int f = 0; f < 6; f++)
    for (int dp = 1; dp <= 2; dp++)
      for (int a = 1; a <= 3; a++)
        for (int k = 0; k < 24; k++) {
          int i = wf6[k];
          for (int q = 0; q < a; q++) i = C6.perms[f][dp - 1][i];
          if (in6[i] < 0) { fprintf(stderr, "a move takes a wing facelet out of the orbit\n"); return 1; }
          mw[f][dp][a][k] = in6[i];
        }

  // 1 and 2: the lines
  std::vector<Run> runs;
  for (int N = 4; N <= maxN; N++)
    for (int d = 2; d <= N / 2; d++) runs.emplace_back(N, d);
  FILE *f = fopen(path.c_str(), "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); return 1; }
  std::map<std::vector<int>, int> cyc;  // 3-cycle (dst form) -> shortest line length
  std::map<int, long> lenH;
  long lines = 0, bad = 0, notCyc = 0, side = 0, dup = 0;
  int longest = 0;
  char buf[1 << 14];
  while (fgets(buf, sizeof buf, f)) {
    std::string l = buf;
    while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
    if (l.empty() || l[0] == '#') continue;
    lines++;
    std::vector<cc::Mv> mv;
    bool good = cc::parseMoves(l, mv) && !mv.empty();
    for (auto &m : mv) good &= m.depth == 1 || m.depth == 2;
    if (!good) { if (bad++ < 5) printf("  bad line: %s\n", l.c_str()); continue; }
    std::vector<int> W(24), G(24), Gi(24), P(24);
    for (int k = 0; k < 24; k++) W[k] = G[k] = k;
    for (auto &m : mv) {
      for (int k = 0; k < 24; k++) W[k] = mw[m.face][m.depth][m.amt][W[k]];
      if (m.depth == 1) for (int k = 0; k < 24; k++) G[k] = mw[m.face][1][m.amt][G[k]];
    }
    for (int k = 0; k < 24; k++) Gi[G[k]] = k;
    for (int k = 0; k < 24; k++) P[k] = relative ? Gi[W[k]] : W[k];  // the 3-cycle to check: R or W
    int moved = 0;
    for (int k = 0; k < 24; k++) moved += P[k] != k;
    int cl = 0;  // a 3-cycle: three moved wings in one cycle
    for (int k = 0; k < 24; k++) if (P[k] != k) { cl = 1; for (int j = P[k]; j != k; j = P[j]) cl++; break; }
    if (coresOnly) {
      bool sn[24] = {};
      int c = 0;
      for (int k = 0; k < 24; k++) if (!sn[k]) { c++; for (int j = k; !sn[j]; j = P[j]) sn[j] = true; }
      if (moved == 0 || ((24 - c) & 1)) { if (notCyc++ < 5) printf("  relative effect odd or identity: %s\n", l.c_str()); continue; }
      for (auto &R : runs)
        if (!R.check(mv, W.data(), relative)) { if (side++ < 5) printf("  side effect on %dx%dx%d depth %d: %s\n", R.N, R.N, R.N, R.d, l.c_str()); break; }
      lenH[mv.size()]++;
      continue;
    }
    if (moved != 3 || cl != 3) { if (notCyc++ < 5) printf("  not a 3-cycle: %s\n", l.c_str()); continue; }
    for (auto &R : runs)
      if (!R.check(mv, W.data(), relative)) { if (side++ < 5) printf("  side effect on %dx%dx%d depth %d: %s\n", R.N, R.N, R.N, R.d, l.c_str()); good = false; break; }
    if (!good) continue;
    const int len = mv.size();
    auto it = cyc.find(P);
    if (it != cyc.end()) { dup++; it->second = std::min(it->second, len); }
    else cyc[P] = len;
    lenH[len]++;
  }
  fclose(f);
  if (coresOnly) {
    printf("lines: %ld, %ld bad, %ld odd or identity, %ld with a side effect (N 4..%d, %zu size/depth cases); lengths:", lines, bad, notCyc, side, maxN, runs.size());
    for (auto &[l, n] : lenH) printf(" %d:%ld", l, n);
    const bool okc = !bad && !notCyc && !side && lines > 0;
    printf("\n%s: every line keeps centres colour-solved and moves everything outside the orbit only as its outer turns do (%.0fs)\n", okc ? "PASS" : "FAIL", now() - t0);
    return okc ? 0 : 1;
  }
  for (auto &[p, len] : cyc) longest = std::max(longest, len);
  std::map<int, long> distH;
  for (auto &[p, len] : cyc) distH[len]++;
  printf("1. lines: %ld, %ld bad, %ld not a 3-cycle, %ld with a side effect (N 4..%d, %zu size/depth cases), %ld repeat a 3-cycle\n", lines, bad, notCyc, side, maxN,
         runs.size(), dup);
  printf("2. distinct 3-cycles: %zu of %d, longest %d; by length:", cyc.size(), 24 * 23 * 22 / 3, longest);
  for (auto &[l, n] : distH) printf(" %d:%ld", l, n);
  printf("\n");
  ok &= !bad && !notCyc && !side && cyc.size() == 24 * 23 * 22 / 3;

  // 3: peeling, per cycle type of an even permutation
  {
    std::vector<std::vector<int>> parts;
    std::vector<int> cur;
    partitions(24, 24, cur, parts);
    std::vector<std::vector<int>> three;
    for (auto &[p, len] : cyc) three.push_back(p);
    long types = 0, stuck = 0;
    int maxNeed = 0;
    for (auto &pt : parts) {
      int even = 0;
      for (int c : pt) even += (c - 1) & 1;
      if (even & 1) continue;  // odd permutation
      types++;
      int p[24], k = 0;  // representative: cycles on consecutive wings
      for (int c : pt) { for (int t = 0; t < c; t++) p[k + t] = k + (t + 1) % c; k += c; }
      const int n0 = need(p);
      maxNeed = std::max(maxNeed, n0);
      if (n0 == 0) { bool id = true; for (int t = 0; t < 24; t++) id &= p[t] == t; if (!id) stuck++; continue; }
      bool found = false;
      for (auto &s : three) {
        int q[24];
        for (int t = 0; t < 24; t++) q[t] = s[p[t]];
        if (need(q) == n0 - 1) { found = true; break; }
      }
      if (!found) stuck++;
    }
    printf("3. even cycle types: %ld; %ld with no lowering 3-cycle; largest need %d\n", types, stuck, maxNeed);
    ok &= stuck == 0 && maxNeed <= 12 && !cyc.empty();
  }

  // 4: the parity fix
  {
    long cases = 0, fails = 0;
    for (int N = 4; N <= maxPar; N++) {
      cc::Cube C(N);
      const auto cls = classes(C);
      std::vector<int> depths;
      for (int d = 2; d <= N / 2; d++) if (!(N % 2 == 1 && d == (N + 1) / 2)) depths.push_back(d);
      std::vector<std::vector<int>> wfd(N);
      for (int d : depths) wfd[d] = cc::wingFacelets(C, d);
      for (int X = 1; X < (1 << depths.size()); X++) {
        cases++;
        std::vector<cc::Mv> mv;
        for (int rep = 0; rep < 5; rep++) {
          for (size_t i = 0; i < depths.size(); i++) if (X >> i & 1) mv.push_back({2, depths[i], 1});
          if (rep < 4) mv.push_back({5, 1, 2});
        }
        std::vector<int> a(C.pos.size());
        for (size_t i = 0; i < a.size(); i++) a[i] = i;
        play(C, mv, a);
        bool good = (int)mv.size() == 4 + 5 * __builtin_popcount(X);
        for (size_t j = 0; j < a.size() && good; j++) {
          if (cls[j] == 0) good = C.faceOf[a[j]] == C.faceOf[j];
          else if (cls[j] == 1) good = a[j] == (int)j;
          else {
            const int d = cls[j] - 2;
            const size_t i = std::find(depths.begin(), depths.end(), d) - depths.begin();
            if (!(X >> i & 1)) good = a[j] == (int)j;
          }
        }
        for (size_t i = 0; i < depths.size() && good; i++) {
          const auto &w = wfd[depths[i]];
          std::vector<int> at(C.pos.size(), -1);
          for (int k = 0; k < 24; k++) at[w[k]] = k;
          int p[24];
          for (int k = 0; k < 24; k++) { p[k] = at[a[w[k]]]; if (p[k] < 0) { good = false; break; } }
          if (!good) break;
          bool seen[24] = {};
          int c = 0;
          for (int k = 0; k < 24; k++) if (!seen[k]) { c++; for (int j = k; !seen[j]; j = p[j]) seen[j] = true; }
          const bool odd = (24 - c) & 1;
          good = odd == (bool)(X >> i & 1);
        }
        if (!good && fails++ < 5) printf("  parity fix fails on %dx%dx%d, set %d\n", N, N, N, X);
      }
    }
    printf("4. parity fix: %ld (size, orbit set) cases on N 4..%d, %ld fail\n", cases, maxPar, fails);
    ok &= fails == 0;
  }
  if (relative)
    printf("%s: every wing orbit is solved relative to the frame in at most 5 + 12 x %d = %d moves, plus 4 once, keeping centres colour-solved and "
           "moving everything else outside the orbit only as the outer turns do; then one 3x3x3 solve of the frame, at most 20 (%.0fs)\n",
           ok ? "PASS" : "FAIL", longest, 5 + 12 * longest, now() - t0);
  else
    printf("%s: every wing orbit is solved in at most 5 + 12 x %d = %d moves, plus 4 once, keeping centres colour-solved and everything outside the orbit "
           "in place (%.0fs)\n", ok ? "PASS" : "FAIL", longest, 5 + 12 * longest, now() - t0);
  return ok ? 0 : 1;
}
