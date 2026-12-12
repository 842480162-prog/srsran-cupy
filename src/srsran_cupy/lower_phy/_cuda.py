"""GPU-only OFDM kernels and reusable single-stream cuFFT workspace."""
import numpy as np

from ..common.backend import xp

# Grid y indexes [slot, port, symbol]. The waveform is packed [port, time],
# so the CP start table is shared across ports and includes an end sentinel.
_SRC = r'''
__device__ inline float2 mul(float2 a, float2 b) {
    return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}
__device__ inline int sym(int row, int ports, int L) {
    return (row / (ports*L))*L + row%L;
}
extern "C" __global__ void map_bins(const float2* g, float2* bins, int N, int K) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i >= N) return;
    int k = (i < K/2) ? i+K/2 : i-N+K/2;
    bins[row*N + i] = (k >= 0) ? g[row*K + k] : make_float2(0.f, 0.f);
}
extern "C" __global__ void pack_cp(const float2* body, float2* wave, const int* start,
        const float2* phase, int N, int ports, int L, int samples) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, row = blockIdx.y;
    int s = sym(row, ports, L), port = (row/L)%ports;
    int len = start[s+1]-start[s];
    if (i >= len) return;
    int j = i-(len-N);
    wave[port*samples+start[s]+i] = mul(body[row*N+(j<0 ? j+N : j)], phase[s]);
}
extern "C" __global__ void unpack(const float2* wave, float2* body, const int* start,
        int N, int ports, int L, int samples, int offset) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i >= N) return;
    int s = sym(row, ports, L), port = (row/L)%ports;
    body[row*N+i] = wave[port*samples+start[s+1]-N-offset+i];
}
extern "C" __global__ void extract(const float2* bins, float2* g, const float2* phase,
        const float2* window, int N, int ports, int L, int K, int offset) {
    int k = blockIdx.x*blockDim.x + threadIdx.x, row = blockIdx.y;
    if (k >= K) return;
    int i = k-K/2;
    float2 z = mul(bins[row*N+(i<0 ? i+N : i)], phase[sym(row, ports, L)]);
    g[row*K+k] = offset ? mul(z, window[k]) : z;
}
'''
_map, _pack, _unpack, _extract = [xp.RawKernel(_SRC, name) for name in
                                  ('map_bins', 'pack_cp', 'unpack', 'extract')]


class Workspace:
    def __init__(self, n, k, symbols, ports, starts, phase, window, offset, tx, shared):
        from cupy.cuda import cufft
        self.stream = xp.cuda.get_current_stream()
        rows = (len(starts) - 1) * ports
        if shared is None:
            self.a = xp.empty((rows, n), dtype=xp.complex64)
            self.b = xp.empty_like(self.a)
            self.plan = cufft.Plan1d(n, cufft.CUFFT_C2C, rows)
            self.ramp = None if tx else xp.asarray(window, dtype=xp.complex64)
        else:
            # Different starting slots have different CP/phase tables but identical
            # cuFFT dimensions. Same-stream ordering makes scratch reuse safe.
            self.a, self.b, self.plan, self.ramp = shared.a, shared.b, shared.plan, shared.ramp
        self.direction = cufft.CUFFT_INVERSE if tx else cufft.CUFFT_FORWARD
        # Both cuFFT directions are unnormalised, matching srsRAN.
        start = xp.asarray(starts, dtype=xp.int32)
        coef = xp.asarray(phase, dtype=xp.complex64)
        dims = tuple(map(np.int32, (n, ports, symbols)))
        samples = np.int32(starts[-1])
        self.block = (256,)

        def grid(width):
            return ((int(width) + 255) // 256, rows)

        if tx:
            self.first = (_map, grid(n), (np.int32(n), np.int32(k)))
            self.last = (_pack, grid(np.diff(starts).max()), (start, coef, *dims, samples))
        else:
            self.first = (_unpack, grid(n), (start, *dims, samples, np.int32(offset)))
            self.last = (_extract, grid(k), (coef, self.ramp, *dims, np.int32(k), np.int32(offset)))

    def run(self, x, out):
        pre, grid, args = self.first
        pre(grid, self.block, (x, self.a, *args))
        self.plan.fft(self.a, self.b, self.direction)
        post, grid, args = self.last
        post(grid, self.block, (self.b, out, *args))


class SlotGraph:
    """Private fixed-address buffers. Replay copies both ways, never returns scratch."""
    def __init__(self, owner, layout, input_shape, output_shape):
        self._owner = owner
        self._config = owner._config()
        self._workspace = layout.workspace
        stream = self._workspace.stream
        self._input = xp.zeros(input_shape, dtype=xp.complex64)
        self._output = xp.empty(output_shape, dtype=xp.complex64)
        self._workspace.run(self._input, self._output)  # compile before capture
        stream.synchronize()
        stream.begin_capture()
        try:
            self._workspace.run(self._input, self._output)
        finally:
            self._graph = stream.end_capture()

    def replay(self, x):
        if self._config != self._owner._config():
            raise RuntimeError('OFDM configuration changed; recapture the graph')
        if xp.cuda.get_current_stream().ptr != self._workspace.stream.ptr:
            raise RuntimeError('replay on the capture stream')
        if not isinstance(x, xp.ndarray) or x.shape != self._input.shape or x.dtype != xp.complex64:
            raise ValueError('expected a device complex64 array of the captured shape')
        if x.device.id != self._input.device.id:
            raise ValueError('wrong device for graph input')
        xp.copyto(self._input, x)
        self._graph.launch(stream=self._workspace.stream)
        return self._output.copy()
