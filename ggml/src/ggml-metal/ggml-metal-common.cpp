#include "ggml-metal-common.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-metal-impl.h"

#include <algorithm>
#include <unordered_map>
#include <array>
#include <vector>

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;

    int debug = 0;
};

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->debug = debug;

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    for (size_t i = 0; i < mrs->ranges.size(); i++) {
        const auto & cmp = mrs->ranges[i];

        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) {
            continue;
        }

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        if (mr.p0 < cmp.p1 && mr.p1 >= cmp.p0) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i])) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor);
}

struct node_info {
    ggml_tensor * node;

    std::vector<ggml_tensor *> fused;

    // fused nodes before the last one whose writes others may depend on (the last one's is dst())
    std::vector<ggml_tensor *> extra_dst;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    // helper to add node src and dst ranges
    const auto & h_add = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                if (!ggml_mem_ranges_add_src(mrs, node.node->src[i])) {
                    return false;
                }
            }
        }

        // keep track of the sources of the fused nodes as well
        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_add_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        for (const auto * extra : node.extra_dst) {
            if (!ggml_mem_ranges_add_dst(mrs, extra)) {
                return false;
            }
        }

        return ggml_mem_ranges_add_dst(mrs, node.dst());
    };

    // helper to check if a node can run concurrently with the existing set of nodes
    const auto & h_check = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                if (!ggml_mem_ranges_check_src(mrs, node.node->src[i])) {
                    return false;
                }
            }
        }

        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_check_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        for (const auto * extra : node.extra_dst) {
            if (!ggml_mem_ranges_check_dst(mrs, extra)) {
                return false;
            }
        }

        return ggml_mem_ranges_check_dst(mrs, node.dst());
    };

    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, node0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                if (!h_safe(node1.op())) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, node1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

int ggml_metal_inkling_fusion_span(const ggml_cgraph * gf, int first, int end) {
    static constexpr ggml_op clip[] = {
        GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE,
        GGML_OP_FILL, GGML_OP_DIV, GGML_OP_CLAMP, GGML_OP_MUL,
    };
    static constexpr ggml_op situ[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };

    const auto * node = gf->nodes[first];
    const ggml_op * ops;
    int count;
    switch (node->op_params[GGML_INKLING_FUSION_PARAM]) {
        case GGML_INKLING_CLIP: {
            const bool scaled = node->op == GGML_OP_MUL;
            ops = clip + (scaled ? 0 : 1);
            count = scaled ? 9 : 8;
        } break;
        case GGML_INKLING_SITU:
            ops = situ;
            count = 9;
            break;
        default:
            return 0;
    }
    if (first + count > end) {
        return 0;
    }
    int indices[9];
    for (int i = 0; i < count; ++i) {
        indices[i] = first + i;
    }
    return ggml_can_fuse_subgraph_ext(gf, indices, count, ops, &indices[count - 1], 1) ? count : 0;
}

void ggml_graph_optimize(ggml_cgraph * gf) {
    constexpr int MAX_FUSE = 16;

    const int n = gf->n_nodes;

    enum ggml_op ops[MAX_FUSE];

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // nodes already packed with an earlier node
    std::vector<bool> taken(n, false);

    // Inkling loop control tail (llama_model_inkling2_loop::graph::control): (cur - tanh(f)*cur) + tanh(g)*msg,
    // as TANH, MUL, SUB, TANH, MUL, ADD. The group is placed at the ADD, so one kernel can compute it after
    // both projections (ggml_metal_op_inkling_ctrl); its other nodes move down to it, which needs them to be
    // read by nothing but the group and nothing passed over to write into what they read.
    std::unordered_map<int, std::array<int, 5>> ctrl_at;
    {
        // other models have no such ADD, so they only pay for this first pass
        const auto is_sub_mul = [](const ggml_tensor * a, const ggml_tensor * b) {
            return a->op == GGML_OP_SUB && b->op == GGML_OP_MUL;
        };
        std::vector<int> candidates;
        for (int k = 0; k < n; k++) {
            const ggml_tensor * add = gf->nodes[k];
            if (add->op == GGML_OP_ADD && add->type == GGML_TYPE_F32 && add->src[0] && add->src[1] &&
                    (is_sub_mul(add->src[0], add->src[1]) || is_sub_mul(add->src[1], add->src[0]))) {
                candidates.push_back(k);
            }
        }
        std::unordered_map<const ggml_tensor *, int> index_of;
        if (!candidates.empty()) {
            for (int i = 0; i < n; i++) {
                index_of[gf->nodes[i]] = i;
            }
        }
        const auto is_tanh = [](const ggml_tensor * t) {
            return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH;
        };
        for (int k : candidates) {
            ggml_tensor * add = gf->nodes[k];
            ggml_tensor * sub = add->src[0]->op == GGML_OP_SUB ? add->src[0] : add->src[1]->op == GGML_OP_SUB ? add->src[1] : nullptr;
            ggml_tensor * mg  = sub == add->src[0] ? add->src[1] : add->src[0];
            if (!sub || mg->op != GGML_OP_MUL) {
                continue;
            }
            ggml_tensor * cur = sub->src[0];
            ggml_tensor * mf  = sub->src[1];
            if (mf->op != GGML_OP_MUL) {
                continue;
            }
            ggml_tensor * tf = is_tanh(mf->src[0]) && mf->src[1] == cur ? mf->src[0] : is_tanh(mf->src[1]) && mf->src[0] == cur ? mf->src[1] : nullptr;
            ggml_tensor * tg = is_tanh(mg->src[0]) ? mg->src[0] : is_tanh(mg->src[1]) ? mg->src[1] : nullptr;
            if (!tf || !tg || tf == tg) {
                continue;
            }
            ggml_tensor * msg = tg == mg->src[0] ? mg->src[1] : mg->src[0];
            const ggml_tensor * all[] = { tf, mf, sub, tg, mg, add, cur, msg, tf->src[0], tg->src[0] };
            bool ok = true;
            for (const ggml_tensor * t : all) {
                ok = ok && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, add);
            }
            int idx[5] = { -1, -1, -1, -1, -1 };
            const ggml_tensor * inner[5] = { tf, mf, sub, tg, mg };
            for (int a = 0; ok && a < 5; a++) {
                const auto it = index_of.find(inner[a]);
                ok = it != index_of.end() && it->second < k && !taken[it->second] &&
                     ggml_node_get_use_count(gf, it->second) == 1 && !(inner[a]->flags & GGML_TENSOR_FLAG_OUTPUT);
                idx[a] = ok ? it->second : -1;
            }
            // nothing passed over writes into the group's inputs
            const int first = ok ? std::min({ idx[0], idx[1], idx[2], idx[3], idx[4] }) : k;
            const ggml_tensor * inputs[] = { cur, msg, tf->src[0], tg->src[0] };
            for (int j = first + 1; ok && j < k; j++) {
                const ggml_tensor * t = gf->nodes[j];
                if (ggml_op_is_empty(t->op) || !t->view_src) continue;
                for (const ggml_tensor * in : inputs) {
                    const ggml_tensor * base = in->view_src ? in->view_src : in;
                    if (t->view_src == base) ok = false;
                }
            }
            if (ok) {
                ctrl_at[k] = { idx[0], idx[1], idx[2], idx[3], idx[4] };
                for (int a = 0; a < 5; a++) taken[idx[a]] = true;
            }
        }
    }

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    for (int i = 0; i < n; i++) {
        if (taken[i]) {
            continue;
        }

        node_info node = {
            /*.node      =*/ gf->nodes[i],
            /*.fused     =*/ {},
            /*.extra_dst =*/ {},
        };

        const auto ctrl = ctrl_at.find(i);
        if (ctrl != ctrl_at.end()) {
            node.node = gf->nodes[ctrl->second[0]];
            for (int a = 1; a < 5; a++) {
                node.add_fused(gf->nodes[ctrl->second[a]]);
            }
            node.add_fused(gf->nodes[i]);
            nodes.push_back(std::move(node));
            continue;
        }

        // keep a one-token gated delta net next to the copy of its new state into the cache, so the
        // kernel can write the state there directly (ggml_metal_op_gated_delta_net)
        if (node.op() == GGML_OP_GATED_DELTA_NET && i + 1 < n &&
                gf->nodes[i + 1]->op == GGML_OP_VIEW && gf->nodes[i + 1]->view_src == gf->nodes[i]) {
            ggml_tensor * view = gf->nodes[i + 1];
            for (int j = i + 2; j < n && j < i + MAX_FUSE; j++) {
                ggml_tensor * cpy = gf->nodes[j];
                if (cpy->op != GGML_OP_CPY || cpy->src[0] != view) {
                    continue;
                }
                // moving the copy before the nodes in between must not reorder any access to it or to its destination
                const ggml_tensor * dst_base = cpy->src[1]->view_src ? cpy->src[1]->view_src : cpy->src[1];
                bool clear = !taken[j];
                int dst_view = -1; // the copy's destination view, when it is a node in between, moves with it
                for (int k = i + 2; clear && k < j; k++) {
                    const ggml_tensor * t = gf->nodes[k];
                    if (t == cpy->src[1] && t->op == GGML_OP_VIEW && !taken[k]) {
                        dst_view = k;
                        continue;
                    }
                    if (t == cpy->src[1] || t == dst_base || (t->view_src && t->view_src == dst_base)) {
                        clear = false;
                    }
                    for (int s = 0; clear && s < GGML_MAX_SRC && t->src[s]; s++) {
                        const ggml_tensor * u = t->src[s];
                        if (u == cpy || u == view || u == cpy->src[1] || u == dst_base || u->view_src == dst_base) {
                            clear = false;
                        }
                    }
                }
                if (clear) {
                    node.add_fused(view);
                    taken[i + 1] = true;
                    if (dst_view >= 0) {
                        node.add_fused(gf->nodes[dst_view]);
                        taken[dst_view] = true;
                    }
                    node.add_fused(cpy);
                    taken[j] = true;
                }
                break;
            }
            if (taken[i + 1]) {
                nodes.push_back(std::move(node));
                continue;
            }
        }

        // keep the MoE routing chain ARGSORT, GET_ROWS, SUM_ROWS, CLAMP, DIV together (with the views between
        // them), so one kernel can compute it (ggml_metal_op_argsort_topk_norm)
        if (node.op() == GGML_OP_ARGSORT) {
            static const ggml_op chain[] = { GGML_OP_GET_ROWS, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV };
            int next = 0;
            int end  = -1;
            for (int j = i + 1; j < n && j < i + MAX_FUSE && end < 0; j++) {
                const ggml_tensor * t = gf->nodes[j];
                if (taken[j]) {
                    break;
                }
                if (ggml_op_is_empty(t->op)) {
                    continue;
                }
                if (t->op != chain[next]) {
                    break;
                }
                if (++next == 4) {
                    end = j;
                }
            }
            if (end >= 0) {
                for (int j = i + 1; j <= end; j++) {
                    node.add_fused(gf->nodes[j]);
                    taken[j] = true;
                }
                nodes.push_back(std::move(node));
                continue;
            }
        }

        // keep a short convolution of 1-4 Inkling tokens together (llama_model_inkling2_loop::graph::convolve):
        // the CONCAT of the past inputs and the new ones, the copies of its tails into the cache's rollback
        // planes, the SSM_CONV, the residual ADD and the SCALE, with the views between them, so one kernel can
        // compute it (ggml_metal_op_inkling_conv). The copies must already follow the CONCAT; the later nodes
        // move up, which needs every input they read to be computed before the CONCAT.
        if (node.op() == GGML_OP_CONCAT && ggml_get_op_params_i32(node.node, 0) == 0 && node.node->src[1] &&
                node.node->src[1]->ne[0] >= 1 && node.node->src[1]->ne[0] <= 4 &&
                node.node->ne[0] == 3 + node.node->src[1]->ne[0] && node.node->ne[2] == 1 && node.node->ne[3] == 1) {
            ggml_tensor * x = node.node;
            std::vector<int> group;
            std::vector<int> cpys;
            // the tail views and the copies into the cache, with only views in between; a view joins the group
            // only when a copy of a tail follows it
            std::vector<int> views;
            int last = i;
            for (int j = i + 1; j < n && j < i + 16 && !taken[j] && cpys.size() < 4; j++) {
                ggml_tensor * t = gf->nodes[j];
                if (t->op == GGML_OP_VIEW) {
                    views.push_back(j);
                    continue;
                }
                if (t->op != GGML_OP_CPY || t->src[0]->view_src != x) {
                    break;
                }
                group.insert(group.end(), views.begin(), views.end());
                views.clear();
                group.push_back(j);
                cpys.push_back(j);
                last = j;
            }
            // the convolution, its reshape, the residual add and the scale
            const ggml_op chain[] = { GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE };
            int found = 0;
            const ggml_tensor * prev = x;
            std::vector<int> moved;
            for (int k = last + 1; !cpys.empty() && found < 4 && k < n && k < i + 64; k++) {
                ggml_tensor * t = gf->nodes[k];
                const bool next = t->op == chain[found] && !taken[k] &&
                    (t->src[0] == prev || (chain[found] == GGML_OP_ADD && t->src[1] == prev));
                if (next) {
                    moved.push_back(k);
                    prev = t;
                    found++;
                }
            }
            bool ok = found == 4;
            // every source of a moved node is a weight, an earlier node, or in the group
            for (size_t a = 0; ok && a < moved.size(); a++) {
                const ggml_tensor * m = gf->nodes[moved[a]];
                for (int s = 0; ok && s < GGML_MAX_SRC && m->src[s]; s++) {
                    const ggml_tensor * src = m->src[s];
                    bool known = src == x || src->op == GGML_OP_NONE;
                    for (size_t b = 0; !known && b < a; b++) known = src == gf->nodes[moved[b]];
                    for (int k = 0; !known && k < i; k++) known = gf->nodes[k] == src;
                    ok = known;
                    // no node passed over writes into what it reads
                    const ggml_tensor * base = src->view_src ? src->view_src : src;
                    for (int k = last + 1; ok && k < moved[a]; k++) {
                        const ggml_tensor * t = gf->nodes[k];
                        if (std::find(moved.begin(), moved.end(), k) != moved.end()) continue;
                        // views only read; anything else on a view of it writes into it
                        if (t->view_src == base && !ggml_op_is_empty(t->op)) ok = false;
                    }
                }
            }
            if (ok) {
                for (int k : group) {
                    node.add_fused(gf->nodes[k]);
                    taken[k] = true;
                }
                for (int k : cpys) {
                    node.extra_dst.push_back(gf->nodes[k]);
                }
                for (int k : moved) {
                    node.add_fused(gf->nodes[k]);
                    taken[k] = true;
                }
                nodes.push_back(std::move(node));
                continue;
            }
        }

        // fuse only ops that start with these operations
        // can be expanded when needed
        const int inkling_fusion = ggml_metal_inkling_fusion_span(gf, i, n);
        if (inkling_fusion > 0) {
            for (int k = 1; k < inkling_fusion; ++k) {
                node.add_fused(gf->nodes[++i]);
            }
        } else if (node.op() == GGML_OP_ADD ||
            node.op() == GGML_OP_NORM ||
            node.op() == GGML_OP_RMS_NORM) {
            ops[0] = node.op();

            int f = i + 1;
            while (f < n && f < i + MAX_FUSE) {
                // nodes packed into a group above stay there
                if (taken[f]) {
                    break;
                }
                // conservatively allow fusing only these ops
                // can be expanded when needed
                if (gf->nodes[f]->op != GGML_OP_ADD &&
                    gf->nodes[f]->op != GGML_OP_MUL &&
                    gf->nodes[f]->op != GGML_OP_NORM &&
                    gf->nodes[f]->op != GGML_OP_RMS_NORM) {
                    break;
                }
                ops[f - i] = gf->nodes[f]->op;
                f++;
            }

            f -= i;
            for (; f > 1; f--) {
                if (ggml_can_fuse(gf, i, ops, f)) {
                    break;
                }
            }

            // add the fused tensors into the node info so we can unfuse them later
            for (int k = 1; k < f; k++) {
                ++i;

                // the .dst() becomes the last fused tensor
                node.add_fused(gf->nodes[i]);
            }
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }
}
