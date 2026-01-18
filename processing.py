import torch
import torch.nn.functional as F
import kornia
import cv2

class Processor:
    def __init__(self):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Processor initialized on device: {self.device}")
        
        # Buffers for flow
        self.prev_frame = None
        
        # Kernels for Horn-Schunck (Average kernel)
        self.avg_kernel = torch.tensor([[1/12, 1/6, 1/12],
                                        [1/6,  0,   1/6],
                                        [1/12, 1/6, 1/12]], device=self.device).view(1, 1, 3, 3)

    def to_tensor(self, frame):
        # Convert HWC numpy (BGR) to BCHW tensor (RGB) normalized
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = kornia.image_to_tensor(frame_rgb, keepdim=False).float() / 255.0
        return tensor.to(self.device)

    def run_canny(self, tensor_bchw, low_threshold, high_threshold):
        # kornia.filters.canny returns (magnitude, edges)
        # We need to construct the thresholds carefully or use the Canny function
        # Kornia's canny expects (B, C, H, W) and returns (B, 1, H, W) magnitude and edges
        
        # Clamp thresholds to (0, 1) to avoid Kornia validation errors
        eps = 1e-4
        low_threshold = max(eps, min(1.0 - 2 * eps, low_threshold))
        high_threshold = max(2 * eps, min(1.0 - eps, high_threshold))
        
        # Ensure low_threshold < high_threshold
        if low_threshold >= high_threshold:
            low_threshold = high_threshold - eps
        
        # Note: Kornia's canny API might utilize hysteresis internally or return raw magnitude
        # Kornia 0.7+ API: kornia.filters.canny(input, low_threshold, high_threshold, kernel_size, hysteresis)
        
        magnitude, edges = kornia.filters.canny(tensor_bchw, 
                                                low_threshold=low_threshold, 
                                                high_threshold=high_threshold, 
                                                kernel_size=(5, 5), 
                                                hysteresis=True)
        
        # Clamp and convert to visualization
        return edges

    def run_optical_flow(self, curr_gray_tensor):
        # Implementation of Horn-Schunck Optical Flow on MPS
        # curr_gray_tensor: (B, 1, H, W)
        
        if self.prev_frame is None:
            self.prev_frame = curr_gray_tensor
            return torch.zeros_like(curr_gray_tensor).repeat(1, 3, 1, 1) # Return black

        prev = self.prev_frame
        curr = curr_gray_tensor
        
        # 1. Gradients
        # We can use kornia spatial_gradient
        grads = kornia.filters.spatial_gradient(prev, mode='sobel', order=1) # B, C, 2, H, W
        Ix = grads[:, :, 0, :, :]
        Iy = grads[:, :, 1, :, :]
        It = curr - prev
        
        # 2. Iterative solution (Horn-Schunck)
        # u, v initialization (0)
        u = torch.zeros_like(prev)
        v = torch.zeros_like(prev)
        
        # Parameters
        alpha = 1.0 # Smoothness weight
        iters = 10   # Number of iterations (limited for real-time)
        
        for _ in range(iters):
            u_avg = F.conv2d(u, self.avg_kernel, padding=1)
            v_avg = F.conv2d(v, self.avg_kernel, padding=1)
            
            p = Ix * u_avg + Iy * v_avg + It
            d = alpha**2 + Ix**2 + Iy**2
            
            u = u_avg - Ix * (p / (d + 1e-6))
            v = v_avg - Iy * (p / (d + 1e-6))
            
        self.prev_frame = curr
        
        # Convert flow (u, v) to RGB visualization
        # Use simple mapping: R=u, G=v, B=0 (or polar conversion)
        # For simplicity in torch:
        
        # Normalize for display
        flow_mag = torch.sqrt(u**2 + v**2)
        # Normalize flow to 0-1 range roughly
        flow_vis = torch.cat([
            0.5 + u * 5,  # Red channel (scale factor 5 for visibility)
            0.5 + v * 5,  # Green
            flow_mag * 5  # Blue (Magnitude)
        ], dim=1)
        
        flow_vis = torch.clamp(flow_vis, 0, 1)
        return flow_vis

    def process_frame(self, frame_bgr, canny_low, canny_high):
        import time
        metrics = {}
        
        # 1. Preprocess
        t0 = time.time()
        input_tensor = self.to_tensor(frame_bgr) # (1, 3, H, W)
        metrics['preprocess'] = (time.time() - t0) * 1000
        
        # 2. RGB (Pass through)
        rgb_out = input_tensor
        
        # 3. Canny
        t0 = time.time()
        gray_tensor = kornia.color.rgb_to_grayscale(input_tensor)
        canny_edges = self.run_canny(gray_tensor, canny_low, canny_high) # (1, 1, H, W)
        canny_vis = canny_edges.repeat(1, 3, 1, 1) # Make it RGB
        metrics['canny'] = (time.time() - t0) * 1000
        
        # 4. Optical Flow
        t0 = time.time()
        flow_vis = self.run_optical_flow(gray_tensor) # (1, 3, H, W)
        metrics['flow'] = (time.time() - t0) * 1000
        
        # 5. Concatenate Side-by-Side (W dimension is last)
        combined = torch.cat([rgb_out, canny_vis, flow_vis], dim=3)
        
        # Convert back to CPU Numpy for display/streaming
        # Handle squeezing if necessary
        if combined.dim() == 4:
            combined = combined.squeeze(0)
            
        combined_np = kornia.tensor_to_image(combined.byte() if combined.max() > 1.0 else (combined * 255).byte())
        
        # OpenCV uses BGR
        combined_bgr = cv2.cvtColor(combined_np, cv2.COLOR_RGB2BGR)
        return combined_bgr, metrics

