#!/usr/bin/env python3
from collections import Counter, defaultdict
import math


def compress_signatures(signatures):
    mapping = {}
    next_id = 0
    for sig in signatures:
        if sig not in mapping:
            mapping[sig] = next_id
            next_id += 1
    return mapping


def compute_wl1_histograms(graphs, h, strategy=1, max_total_iters=3):
    # Compute and return per-iteration node-color histograms for 1-WL.
    # strategy: 1=stop_on_change (stop when any graph changes, record that change),
    #           2=per_graph (freeze graphs once they stabilize),
    #           3=all_stable (stop when all graphs stable). Default 1.
    # max_total_iters: maximum total iterations to record (including t=0). Default 3.
    ngraphs = len(graphs)
    colors = []
    histograms = [ [] for _ in range(ngraphs) ]

    # initialize colors c0(v) = 0
    for G in graphs:
        colors.append({v: 0 for v in G})
        histograms[len(colors)-1].append(Counter(colors[-1].values()))

    # map max_total_iters to effective h (propagation rounds): total iterations = h+1
    effective_h = min(h, max_total_iters - 1)
    # for strategy 2 we maintain active flags per graph
    active = [True] * ngraphs
    for t in range(effective_h):
        sigs = []
        node_sig_positions = []
        for gi, G in enumerate(graphs):
            node_list = []
            for v in sorted(G.keys()):
                neigh_colors = tuple(sorted(colors[gi][u] for u in G[v]))
                sig = (colors[gi][v], neigh_colors)
                node_list.append((v, sig))
                sigs.append(sig)
            node_sig_positions.append(node_list)

        mapping = compress_signatures(sigs)

        new_colors = []
        for gi, node_list in enumerate(node_sig_positions):
            nc = {}
            for v, sig in node_list:
                nc[v] = mapping[sig]
            new_colors.append(nc)

        new_histograms = [Counter(nc.values()) for nc in new_colors]

        if strategy == 1:
            # stop_on_change: if all new == last (no change) -> stop without record
            all_same = True
            for gi in range(ngraphs):
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    all_same = False
                    break
            if all_same:
                break
            # otherwise record change and stop
            colors = new_colors
            for gi in range(ngraphs):
                histograms[gi].append(new_histograms[gi])
            break

        elif strategy == 2:
            # per_graph: freeze graphs individually once they stabilize
            for gi in range(ngraphs):
                if not active[gi]:
                    continue
                # if no previous histogram or different => update and keep active
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    # update this graph
                    colors[gi] = new_colors[gi]
                    histograms[gi].append(new_histograms[gi])
                else:
                    # stabilized -> freeze (do not append)
                    active[gi] = False
            # stop if all frozen
            if not any(active):
                break

        else:
            # strategy == 3, all_stable: current behavior - stop when all stable
            all_same = True
            for gi in range(ngraphs):
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    all_same = False
                    break
            if all_same:
                break
            # commit and continue
            colors = new_colors
            for gi in range(ngraphs):
                histograms[gi].append(new_histograms[gi])

    return histograms


def compute_wl1_histograms_fixed(graphs, h):
    # Fixed-iterations 1-WL: run exactly h propagation rounds (produce t=0..h)
    ngraphs = len(graphs)
    colors = []
    histograms = [ [] for _ in range(ngraphs) ]

    for G in graphs:
        colors.append({v: 0 for v in G})
        histograms[len(colors)-1].append(Counter(colors[-1].values()))

    for t in range(h):
        sigs = []
        node_sig_positions = []
        for gi, G in enumerate(graphs):
            node_list = []
            for v in sorted(G.keys()):
                neigh_colors = tuple(sorted(colors[gi][u] for u in G[v]))
                sig = (colors[gi][v], neigh_colors)
                node_list.append((v, sig))
                sigs.append(sig)
            node_sig_positions.append(node_list)

        mapping = compress_signatures(sigs)

        new_colors = []
        for gi, node_list in enumerate(node_sig_positions):
            nc = {}
            for v, sig in node_list:
                nc[v] = mapping[sig]
            new_colors.append(nc)

        colors = new_colors
        for gi in range(ngraphs):
            histograms[gi].append(Counter(colors[gi].values()))

    return histograms


def wl_1_features_all(graphs, h):
    # Build phi using all iterations (t,color) -> count, fixed h iterations
    histograms = compute_wl1_histograms_fixed(graphs, h)
    phis = []
    for gi in range(len(graphs)):
        phi = {}
        for t, counter in enumerate(histograms[gi]):
            for color, cnt in counter.items():
                phi[(t, color)] = cnt
        phis.append(phi)
    return phis, histograms


def wl_1_features_last(graphs, h):
    # Build phi using only the last iteration's colors (fixed h iterations)
    histograms = compute_wl1_histograms_fixed(graphs, h)
    phis = []
    for gi in range(len(graphs)):
        phi = {}
        last_t = len(histograms[gi]) - 1
        if last_t >= 0:
            counter = histograms[gi][last_t]
            for color, cnt in counter.items():
                phi[(last_t, color)] = cnt
        phis.append(phi)
    return phis, histograms


def compute_wl2_histograms(graphs, h, strategy=1, max_total_iters=3):
    # Compute per-iteration ordered-pair color histograms for 2-WL.
    # strategy: 1=stop_on_change, 2=per_graph, 3=all_stable. Default 1.
    # max_total_iters: maximum total iterations to record (including t=0). Default 3.
    ngraphs = len(graphs)
    colors = []
    histograms = [ [] for _ in range(ngraphs) ]

    sigs = []
    pair_positions = []
    for G in graphs:
        nodes = sorted(G.keys())
        node_pairs = []
        for u in nodes:
            for v in nodes:
                sig = (u == v, (v in G[u]))
                node_pairs.append(((u, v), sig))
                sigs.append(sig)
        pair_positions.append(node_pairs)

    mapping = compress_signatures(sigs)

    for pairs in pair_positions:
        c = {}
        for (u, v), sig in pairs:
            c[(u, v)] = mapping[sig]
        colors.append(c)
        histograms[len(colors)-1].append(Counter(c.values()))

    effective_h = min(h, max_total_iters - 1)
    active = [True] * ngraphs
    for t in range(effective_h):
        all_sigs = []
        pair_sig_positions = []
        for gi, G in enumerate(graphs):
            nodes = sorted(G.keys())
            pairs = []
            for u in nodes:
                for v in nodes:
                    entries = tuple(sorted((colors[gi][(u, w)], colors[gi][(w, v)]) for w in nodes))
                    sig = (colors[gi][(u, v)], entries)
                    pairs.append(((u, v), sig))
                    all_sigs.append(sig)
            pair_sig_positions.append(pairs)

        mapping = compress_signatures(all_sigs)

        new_colors = []
        for pairs in pair_sig_positions:
            nc = {}
            for (u, v), sig in pairs:
                nc[(u, v)] = mapping[sig]
            new_colors.append(nc)

        new_histograms = [Counter(nc.values()) for nc in new_colors]

        if strategy == 1:
            all_same = True
            for gi in range(ngraphs):
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    all_same = False
                    break
            if all_same:
                break
            colors = new_colors
            for gi in range(ngraphs):
                histograms[gi].append(new_histograms[gi])
            break

        elif strategy == 2:
            for gi in range(ngraphs):
                if not active[gi]:
                    continue
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    colors[gi] = new_colors[gi]
                    histograms[gi].append(new_histograms[gi])
                else:
                    active[gi] = False
            if not any(active):
                break

        else:
            all_same = True
            for gi in range(ngraphs):
                if len(histograms[gi]) == 0 or new_histograms[gi] != histograms[gi][-1]:
                    all_same = False
                    break
            if all_same:
                break
            colors = new_colors
            for gi in range(ngraphs):
                histograms[gi].append(new_histograms[gi])

    return histograms


def compute_wl2_histograms_fixed(graphs, h):
    # Fixed-iterations 2-WL: run exactly h propagation rounds (produce t=0..h)
    ngraphs = len(graphs)
    colors = []
    histograms = [ [] for _ in range(ngraphs) ]

    sigs = []
    pair_positions = []
    for G in graphs:
        nodes = sorted(G.keys())
        node_pairs = []
        for u in nodes:
            for v in nodes:
                sig = (u == v, (v in G[u]))
                node_pairs.append(((u, v), sig))
                sigs.append(sig)
        pair_positions.append(node_pairs)

    mapping = compress_signatures(sigs)

    for pairs in pair_positions:
        c = {}
        for (u, v), sig in pairs:
            c[(u, v)] = mapping[sig]
        colors.append(c)
        histograms[len(colors)-1].append(Counter(c.values()))

    for t in range(h):
        all_sigs = []
        pair_sig_positions = []
        for gi, G in enumerate(graphs):
            nodes = sorted(G.keys())
            pairs = []
            for u in nodes:
                for v in nodes:
                    entries = tuple(sorted((colors[gi][(u, w)], colors[gi][(w, v)]) for w in nodes))
                    sig = (colors[gi][(u, v)], entries)
                    pairs.append(((u, v), sig))
                    all_sigs.append(sig)
            pair_sig_positions.append(pairs)

        mapping = compress_signatures(all_sigs)

        new_colors = []
        for pairs in pair_sig_positions:
            nc = {}
            for (u, v), sig in pairs:
                nc[(u, v)] = mapping[sig]
            new_colors.append(nc)

        colors = new_colors
        for gi in range(ngraphs):
            histograms[gi].append(Counter(colors[gi].values()))

    return histograms


def wl_2_features_all(graphs, h):
    histograms = compute_wl2_histograms_fixed(graphs, h)
    phis = []
    for gi in range(len(graphs)):
        phi = {}
        for t, counter in enumerate(histograms[gi]):
            for color, cnt in counter.items():
                phi[(t, color)] = cnt
        phis.append(phi)
    return phis, histograms


def wl_2_features_last(graphs, h):
    histograms = compute_wl2_histograms_fixed(graphs, h)
    phis = []
    for gi in range(len(graphs)):
        phi = {}
        last_t = len(histograms[gi]) - 1
        if last_t >= 0:
            counter = histograms[gi][last_t]
            for color, cnt in counter.items():
                phi[(last_t, color)] = cnt
        phis.append(phi)
    return phis, histograms


def dot_phi(phi1, phi2):
    s = 0
    if len(phi1) < len(phi2):
        for k, v in phi1.items():
            s += v * phi2.get(k, 0)
    else:
        for k, v in phi2.items():
            s += v * phi1.get(k, 0)
    return s


def normalized_kernel(phiG, phiH):
    K = dot_phi(phiG, phiH)
    Kgg = dot_phi(phiG, phiG)
    Khh = dot_phi(phiH, phiH)
    denom = math.sqrt(Kgg * Khh)
    if denom == 0:
        return K, Kgg, Khh, 0.0
    return K, Kgg, Khh, K / denom


def build_graph(n, edges):
    G = {i: [] for i in range(n)}
    for u, v in edges:
        G[u].append(v)
        G[v].append(u)
    return G


def print_histograms(histograms, name):
    print(f"Color histograms for {name} per iteration:")
    for t, counter in enumerate(histograms):
        items = sorted(counter.items())
        print(f" t={t}: {items}")


def run_tests():
    eps = 1e-9
    # Default iteration settings
    DEFAULT_H_1WL = 3
    DEFAULT_H_2WL = 2  # you can set to 1 if desired

    # Group 1: Star4 vs C4
    Star4 = build_graph(4, [(0,1),(0,2),(0,3)])
    C4 = build_graph(4, [(0,1),(1,2),(2,3),(3,0)])

    phis_1wl, hists_1wl = wl_1_features_all([Star4, C4], h=DEFAULT_H_1WL)
    K, Kgg, Khh, Knorm = normalized_kernel(phis_1wl[0], phis_1wl[1])
    print("Group 1: Star4 vs C4 (1-WL)")
    print(f" raw K= {K}")
    print(f" self K(Star4,Star4)= {Kgg}")
    print(f" self K(C4,C4)= {Khh}")
    print(f" normalized K= {Knorm}")
    print_histograms(hists_1wl[0], "Star4")
    print_histograms(hists_1wl[1], "C4")
    if Knorm < 1.0 - eps:
        print("PASS: K_norm < 1 as expected")
    else:
        print("FAIL: expected K_norm < 1")

    print("\n---\n")

    # Group 2: C6 vs two disconnected triangles
    C6 = build_graph(6, [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)])
    Triangles = build_graph(6, [(0,1),(1,2),(2,0),(3,4),(4,5),(5,3)])

    # 1-WL test
    phis_1wl_2, hists_1wl_2 = wl_1_features_all([C6, Triangles], h=DEFAULT_H_1WL)
    K1, K1gg, K1hh, K1norm = normalized_kernel(phis_1wl_2[0], phis_1wl_2[1])
    print("Group 2: C6 vs two triangles (1-WL)")
    print(f" raw K= {K1}")
    print(f" self K(C6,C6)= {K1gg}")
    print(f" self K(2Tri,2Tri)= {K1hh}")
    print(f" normalized K= {K1norm}")
    print_histograms(hists_1wl_2[0], "C6")
    print_histograms(hists_1wl_2[1], "2Triangles")
    if abs(K1norm - 1.0) < eps:
        print("PASS: K_norm == 1 as expected")
    else:
        print("FAIL: expected K_norm == 1")

    print("\n---\n")

    # 2-WL test
    phis_2wl, hists_2wl = wl_2_features_all([C6, Triangles], h=DEFAULT_H_2WL)
    K2, K2gg, K2hh, K2norm = normalized_kernel(phis_2wl[0], phis_2wl[1])
    print("Group 2: C6 vs two triangles (2-WL)")
    print(f" raw K= {K2}")
    print(f" self K(C6,C6)= {K2gg}")
    print(f" self K(2Tri,2Tri)= {K2hh}")
    print(f" normalized K= {K2norm}")
    # only print a subset of pair histograms because they're large
    print("Pair-color histograms (showing counts) for C6 and 2Triangles:")
    for t in range(len(hists_2wl[0])):
        print(f" t={t}: C6 colors={sorted(hists_2wl[0][t].items())[:10]}  2Tri colors={sorted(hists_2wl[1][t].items())[:10]}")
    if K2norm < 1.0 - eps:
        print("PASS: K_norm < 1 as expected")
    else:
        print("FAIL: expected K_norm < 1")

    print("\nSummary (中文):")
    print(" 已实现1-WL与2-WL特征提取与归一化核计算，运行了三组合成测试。")
    print(" 1) Star4 vs C4 (1-WL)：预期 K_norm < 1，已检验并输出结果。")
    print(" 2) C6 vs 两个三角形 (1-WL)：预期 K_norm == 1，已检验并输出结果。")
    print(" 3) C6 vs 两个三角形 (2-WL)：预期 K_norm < 1，已检验并输出结果。")


if __name__ == '__main__':
    run_tests()
