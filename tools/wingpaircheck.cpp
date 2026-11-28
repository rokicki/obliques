// wingpaircheck: verify the pair lines of the relative wing method (certificate/wing/relpairs.txt).
//
// The relative wing method (see wing3check --relative) solves each wing orbit relative to the frame by 3-cycles
// from relcycles.txt; a 3-cycle line of length L lowers the orbit's need by one.  certsolve's step rule keeps
// every step at most 8.5 moves per unit of need: it plays a line removing need at <= 8.5 moves per unit when one
// exists; otherwise every unsolved orbit can only be lowered by 3-cycles whose relcycles.txt line has 9 moves,
// and if two or more orbits are unsolved it plays a pair line: one line lowering two orbits by one each, at most
// 17 moves.  Only a last remaining orbit takes 9-move steps alone (at most 12).  So the wings cost at most
// 12 x 8.5 = 102 moves per orbit plus the parity fix (5 per orbit + 4 once), plus 12 x 0.5 = 6 once.
//
// A pair line is a 6x6x6 sequence of outer turns and slice turns of depth 2 (the first orbit) and depth 3 (the
// second orbit).  Its relative effect on an orbit is R = G^-1 W, computed on the depth-2 model (wing3check) with
// the other orbit's slice turns deleted (the second orbit's depth 3 read as 2).  This program uses nothing from the
// solver (certcube.h only).  It checks:
//   1. every line: moves of depth 1..3, at most 17; both relative effects are 3-cycles whose relcycles.txt line
//      has 9 moves (the shortest line given for that 3-cycle);
//   2. side effects on every N in 6..MAXN and every ordered pair of distinct wing depths (a, b) in 2..N/2 (depth
//      2 of the line turned into a, depth 3 into b): every centre facelet keeps its colour, every corner, middle
//      edge and wing facelet of any other depth ends where the outer turns alone take it, and the depth-a and
//      depth-b wings move exactly as the model says;
//   3. coverage: the lines and their images under the 48 cube symmetries (which preserve the conditions of 2)
//      give every ordered pair (t1, t2) of 3-cycles whose relcycles.txt lines have 9 moves.
// At a drifted frame F a line acts on each orbit as F^-1 R F; the coverage is over all pairs, so whatever two
// lowering 3-cycles the orbits need, some line gives them.
//
//   wingpaircheck RELCYCLES RELPAIRS [--maxn N (default 12)]
#include "certcube.h"
#include <algorithm>
#include <array>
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

int main(int argc, char **argv) {
  printf("#");
  for (int i = 0; i < argc; i++) printf(" %s", argv[i]);
  printf("\n");
  int maxN = 12;
  std::vector<std::string> paths;
  for (int i = 1; i < argc; i++) {
    std::string o = argv[i];
    if (o == "--maxn" && i + 1 < argc) maxN = atoi(argv[++i]);
    else if (o[0] == '-') { fprintf(stderr, "unknown option %s\n", o.c_str()); return 1; }
    else paths.push_back(o);
  }
  if (paths.size() != 2) { fprintf(stderr, "usage: wingpaircheck RELCYCLES RELPAIRS [--maxn N]\n"); return 1; }
  if (maxN < 6) { fprintf(stderr, "--maxn must be at least 6\n"); return 1; }
  const double t0 = now();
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
  typedef std::array<int, 24> P;
  // model on the depth-2 reference: W (dst form) and R = G^-1 W
  auto model = [&](const std::vector<cc::Mv> &mv, P &W, P &R) {
    P G, Gi;
    for (int k = 0; k < 24; k++) W[k] = G[k] = k;
    for (auto &m : mv) {
      for (int k = 0; k < 24; k++) W[k] = mw[m.face][m.depth][m.amt][W[k]];
      if (m.depth == 1) for (int k = 0; k < 24; k++) G[k] = mw[m.face][1][m.amt][G[k]];
    }
    for (int k = 0; k < 24; k++) Gi[G[k]] = k;
    for (int k = 0; k < 24; k++) R[k] = Gi[W[k]];
  };
  auto is3 = [](const P &R) {
    int moved = 0, a = -1;
    for (int k = 0; k < 24; k++) if (R[k] != k) { moved++; if (a < 0) a = k; }
    return moved == 3 && R[R[R[a]]] == a;
  };
  auto split = [](const std::vector<cc::Mv> &mv, std::vector<cc::Mv> &ma, std::vector<cc::Mv> &mb) {
    ma.clear(), mb.clear();
    for (auto m : mv) {
      if (m.depth != 3) ma.push_back(m);
      if (m.depth != 2) { if (m.depth == 3) m.depth = 2; mb.push_back(m); }
    }
  };
  // single costs: shortest relcycles.txt line per 3-cycle
  std::map<P, int> cost1;
  {
    FILE *f = fopen(paths[0].c_str(), "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", paths[0].c_str()); return 1; }
    char buf[1 << 14];
    while (fgets(buf, sizeof buf, f)) {
      std::string l = buf;
      while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
      if (l.empty() || l[0] == '#') continue;
      std::vector<cc::Mv> mv;
      bool good = cc::parseMoves(l, mv) && !mv.empty();
      for (auto &m : mv) good &= m.depth == 1 || m.depth == 2;
      if (!good) { fprintf(stderr, "%s: bad line %s\n", paths[0].c_str(), l.c_str()); return 1; }
      P W, R;
      model(mv, W, R);
      if (!is3(R)) { fprintf(stderr, "%s: not a 3-cycle: %s\n", paths[0].c_str(), l.c_str()); return 1; }
      auto it = cost1.find(R);
      if (it == cost1.end() || (int)mv.size() < it->second) cost1[R] = mv.size();
    }
    fclose(f);
  }
  std::set<P> nine;
  for (auto &[R, c] : cost1) if (c == 9) nine.insert(R);
  int worst1 = 0;
  for (auto &[R, c] : cost1) worst1 = std::max(worst1, c);
  printf("relcycles: %zu 3-cycles, longest %d, %zu with a 9-move line\n", cost1.size(), worst1, nine.size());
  bool ok = cost1.size() == 4048 && worst1 <= 9;
  // runs for check 2
  struct Run { int N, a, b; cc::Cube C; std::vector<int> cls, wa, wb, atA, atB; };
  std::vector<Run> runs;
  for (int N = 6; N <= maxN; N++)
    for (int a = 2; a <= N / 2; a++)
      for (int b = 2; b <= N / 2; b++) {
        if (a == b) continue;
        Run r{N, a, b, cc::Cube(N), {}, {}, {}, {}, {}};
        r.cls = classes(r.C);
        r.wa = cc::wingFacelets(r.C, a), r.wb = cc::wingFacelets(r.C, b);
        r.atA.assign(r.C.pos.size(), -1), r.atB.assign(r.C.pos.size(), -1);
        for (int k = 0; k < 24; k++) r.atA[r.wa[k]] = k, r.atB[r.wb[k]] = k;
        runs.push_back(std::move(r));
      }
  // symmetries (face map + reflection)
  std::vector<std::pair<std::array<int, 6>, bool>> syms;
  {
    int perm[3] = {0, 1, 2};
    do for (int sg = 0; sg < 8; sg++) {
      int M[3][3] = {};
      for (int r = 0; r < 3; r++) M[r][perm[r]] = (sg >> r & 1) ? -1 : 1;
      const int det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
      std::array<int, 6> fm;
      for (int f = 0; f < 6; f++) {
        const auto n = cc::Cube::normalOf(f);
        std::array<int, 3> w = {M[0][0] * n[0] + M[0][1] * n[1] + M[0][2] * n[2], M[1][0] * n[0] + M[1][1] * n[1] + M[1][2] * n[2], M[2][0] * n[0] + M[2][1] * n[1] + M[2][2] * n[2]};
        fm[f] = -1;
        for (int g = 0; g < 6; g++) if (cc::Cube::normalOf(g) == w) fm[f] = g;
      }
      syms.push_back({fm, det < 0});
    } while (std::next_permutation(perm, perm + 3));
  }
  // lines
  FILE *f = fopen(paths[1].c_str(), "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", paths[1].c_str()); return 1; }
  std::set<std::pair<P, P>> covered;
  std::map<int, long> lenH;
  long lines = 0, bad = 0, notNine = 0, side = 0, symBad = 0;
  int longest = 0;
  char buf[1 << 14];
  while (fgets(buf, sizeof buf, f)) {
    std::string l = buf;
    while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.pop_back();
    if (l.empty() || l[0] == '#') continue;
    lines++;
    std::vector<cc::Mv> mv, ma, mb;
    bool good = cc::parseMoves(l, mv) && !mv.empty() && mv.size() <= 17;
    for (auto &m : mv) good &= m.depth >= 1 && m.depth <= 3;
    if (!good) { if (bad++ < 5) printf("  bad line (moves of depth 1..3, at most 17): %s\n", l.c_str()); continue; }
    split(mv, ma, mb);
    P WA, RA, WB, RB;
    model(ma, WA, RA);
    model(mb, WB, RB);
    if (!is3(RA) || !is3(RB) || !nine.count(RA) || !nine.count(RB)) { if (notNine++ < 5) printf("  not a pair of 9-move 3-cycles: %s\n", l.c_str()); continue; }
    // 2: stickers
    for (auto &r : runs) {
      std::vector<cc::Mv> m2 = mv, outer;
      for (auto &m : m2) m.depth = m.depth == 2 ? r.a : m.depth == 3 ? r.b : m.depth;
      for (auto &m : m2) if (m.depth == 1) outer.push_back(m);
      std::vector<int> x(r.C.pos.size()), g(r.C.pos.size()), tmp;
      for (size_t i = 0; i < x.size(); i++) x[i] = g[i] = i;
      for (auto &m : m2) r.C.apply(x, m, tmp);
      for (auto &m : outer) r.C.apply(g, m, tmp);
      bool sok = true;
      for (size_t j = 0; j < x.size() && sok; j++) {
        if (r.cls[j] == 0) sok = r.C.faceOf[x[j]] == r.C.faceOf[j];
        else if (r.cls[j] != 2 + r.a && r.cls[j] != 2 + r.b) sok = x[j] == g[j];
      }
      for (int k = 0; k < 24 && sok; k++) sok = r.atA[x[r.wa[WA[k]]]] == k && r.atB[x[r.wb[WB[k]]]] == k;
      if (!sok) { if (side++ < 5) printf("  side effect on %dx%dx%d depths %d+%d: %s\n", r.N, r.N, r.N, r.a, r.b, l.c_str()); good = false; break; }
    }
    if (!good) continue;
    longest = std::max(longest, (int)mv.size());
    lenH[mv.size()]++;
    // 3: symmetry images
    for (auto &[fm, refl] : syms) {
      std::vector<cc::Mv> s2;
      for (auto &m : mv) s2.push_back({fm[m.face], m.depth, refl ? 4 - m.amt : m.amt});
      split(s2, ma, mb);
      P W1, R1, W2, R2;
      model(ma, W1, R1);
      model(mb, W2, R2);
      if (!nine.count(R1) || !nine.count(R2)) { symBad++; continue; }
      covered.insert({R1, R2});
    }
  }
  fclose(f);
  const size_t want = nine.size() * nine.size();
  printf("1-2. lines: %ld, %ld bad, %ld not a pair of 9-move 3-cycles, %ld with a side effect (N 6..%d, %zu size/depth-pair cases); lengths:", lines, bad, notNine, side, maxN, runs.size());
  for (auto &[l, n] : lenH) printf(" %d:%ld", l, n);
  printf("\n3. coverage: %zu of %zu ordered pairs of 9-move 3-cycles (%ld symmetry images outside the set)\n", covered.size(), want, symBad);
  ok = ok && lines > 0 && !bad && !notNine && !side && !symBad && covered.size() == want && longest <= 17;
  printf("%s: whenever every unsolved wing orbit needs a 9-move 3-cycle, one line of at most %d moves lowers two of them; with the step rule\n"
         "every wing orbit costs at most 5 + 12 x 8.5 = 107 moves, plus 4 + 6 once (%.0fs)\n", ok ? "PASS" : "FAIL", longest, now() - t0);
  return ok ? 0 : 1;
}
