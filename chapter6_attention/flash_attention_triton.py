import torch
import triton
import triton.language as tl

@triton.jit
def flash_attn_toy_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    N, D,
    scale,  # 👈 直接从 Python 传进来，不在 Triton 里计算！
    stride_qn, stride_qd,
    stride_kn, stride_kd,
    stride_vn, stride_vd,
    stride_on, stride_od,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = Q_ptr + row * stride_qn + offs_d * stride_qd
    q = tl.load(q_ptrs, mask=offs_d < D, other=0.0)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    # 🔥 再也没有类型报错！scale 直接用！
    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K_ptr + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=(offs_n[:, None] < N) & (offs_d[None, :] < D), other=0.0)

        scores = tl.sum(q[None, :] * k, axis=1) * scale

        m_tile = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_tile)

        p = tl.exp(scores - m_new)
        l_new = l_i * tl.exp(m_i - m_new) + tl.sum(p, axis=0)

        acc = acc * (l_i * tl.exp(m_i - m_new) / l_new)

        v_ptrs = V_ptr + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=(offs_n[:, None] < N) & (offs_d[None, :] < D), other=0.0)

        acc += tl.sum((p / l_new)[:, None] * v, axis=0)

        m_i = m_new
        l_i = l_new

    o_ptrs = O_ptr + row * stride_on + offs_d * stride_od
    tl.store(o_ptrs, acc, mask=offs_d < D)


def flash_attn_toy(q, k, v):
    N, D = q.shape
    o = torch.empty_like(q)

    # 🔥 核心修复：在 PYTHON 里算好 scale，直接传进 kernel！
    scale = 1.0 / (D ** 0.5)

    grid = (N,)
    flash_attn_toy_kernel[grid](
        q, k, v, o,
        N, D,
        scale,  # 👈 这里传进去
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1),
        v.stride(0), v.stride(1),
        o.stride(0), o.stride(1),
        BLOCK_N=32,
        BLOCK_D=64,
    )
    return o


def ref_attn(q, k, v):
    scale = 1.0 / (q.shape[1] ** 0.5)
    s = q @ k.T * scale
    p = torch.softmax(s, dim=-1)
    return p @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda"

    N, D = 128, 64
    q = torch.randn(N, D, device=device, dtype=torch.float32)
    k = torch.randn(N, D, device=device, dtype=torch.float32)
    v = torch.randn(N, D, device=device, dtype=torch.float32)

    o_ref = ref_attn(q, k, v)
    o = flash_attn_toy(q, k, v)

    max_diff = (o - o_ref).abs().max().item()
    print("max diff:", max_diff)