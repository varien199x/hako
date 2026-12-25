//! Pure-Rust zero-dependency Vulkan 1.2+ Compute hybrid backend for Android GPUs
//! (e.g. Pixel 10 Pro XL PowerVR DXT-48-1536, Adreno, Mali).
//!
//! Dynamically loads `libvulkan.so` via `dlopen` (zero external crates, zero link-time dependency),
//! repacks a configurable slice (`POCKET_VK_SPLIT`, default 50%) of `IQ2_S` and `Q4_K` weight rows
//! into zero-overhead 128-row Structure-of-Arrays (`SoA`) unified `HOST_COHERENT` GPU buffers,
//! immediately releases the CPU page-cache duplicates via `MADV_PAGEOUT`/`MADV_DONTNEED`, and runs
//! GPU compute dispatches in parallel with the 6-core ARM64 NEON+DotProd CPU pool on every layer.

#[cfg(target_os = "android")]
mod imp {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::Mutex;

    use crate::gguf::GgmlType;
    use crate::iq_grids::IQ2S_GRID;
    use crate::pool;

    // Embedded pre-compiled SPIR-V compute shaders (~44 KB total)
    const IQ2S_SOA_SPV: &[u8] = include_bytes!("../shaders/iq2s_soa.spv");
    const IQ2S_FFN_GU_SOA_SPV: &[u8] = include_bytes!("../shaders/iq2s_ffn_gu_soa.spv");
    const Q4K_SOA_SPV: &[u8] = include_bytes!("../shaders/q4k_soa.spv");
    const IQ2S_SOA_BATCH_SPV: &[u8] = include_bytes!("../shaders/iq2s_soa_batch.spv");
    const Q4K_SOA_BATCH_SPV: &[u8] = include_bytes!("../shaders/q4k_soa_batch.spv");

    // Vulkan handle typedefs (64-bit Android LP64)
    type VkResult = i32;
    type VkBool32 = u32;
    type VkFlags = u32;
    type VkDeviceSize = u64;
    type VkDeviceAddress = u64;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;
    type VkDevice = *mut c_void;
    type VkQueue = *mut c_void;
    type VkCommandBuffer = *mut c_void;
    type VkBuffer = u64;
    type VkDeviceMemory = u64;
    type VkShaderModule = u64;
    type VkPipelineLayout = u64;
    type VkPipeline = u64;
    type VkCommandPool = u64;
    type VkFence = u64;

    const VK_SUCCESS: VkResult = 0;
    const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);
    const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);

    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
    const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
    const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
    const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
    const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
    const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
    const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1000060000;
    const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1000244001;

    const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x20;
    const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
    const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x2;
    const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x1;
    const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x2;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x4;
    const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x20;
    const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
    const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x2;
    const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x1;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const u8,
        application_version: u32,
        p_engine_name: *const u8,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const u8,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const u8,
    }

    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures {
        // 55 VkBool32 fields (verified against NDK 27 vulkan_core.h):
        // [40] = shaderInt64, [41] = shaderInt16
        f: [VkBool32; 55],
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        features: VkPhysicalDeviceFeatures,
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan11Features {
        s_type: u32,
        p_next: *mut c_void,
        // 12 VkBool32 fields: [0] = storageBuffer16BitAccess
        f: [VkBool32; 12],
    }

    #[repr(C)]
    struct VkPhysicalDeviceVulkan12Features {
        s_type: u32,
        p_next: *mut c_void,
        // 47 VkBool32 fields: [38] = bufferDeviceAddress
        f: [VkBool32; 47],
    }

    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const u8,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const u8,
        p_enabled_features: *const VkPhysicalDeviceFeatures,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkMemoryHeap {
        size: VkDeviceSize,
        flags: VkFlags,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: VkDeviceSize,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }

    #[repr(C)]
    struct VkMemoryRequirements {
        size: VkDeviceSize,
        alignment: VkDeviceSize,
        memory_type_bits: u32,
    }

    #[repr(C)]
    struct VkMemoryAllocateFlagsInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        device_mask: u32,
    }

    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: VkDeviceSize,
        memory_type_index: u32,
    }

    #[repr(C)]
    struct VkBufferDeviceAddressInfo {
        s_type: u32,
        p_next: *const c_void,
        buffer: VkBuffer,
    }

    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }

    #[repr(C)]
    struct VkPushConstantRange {
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
    }

    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const u64,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }

    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkShaderModule,
        p_name: *const u8,
        p_specialization_info: *const c_void,
    }

    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }

    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }

    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }

    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance_info: *const c_void,
    }

    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
    }

    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_semaphore_count: u32,
        p_wait_semaphores: *const u64,
        p_wait_dst_stage_mask: *const VkFlags,
        command_buffer_count: u32,
        p_command_buffers: *const VkCommandBuffer,
        signal_semaphore_count: u32,
        p_signal_semaphores: *const u64,
    }

    #[repr(C)]
    struct PcIq2s {
        w_addr: u64,
        grid_addr: u64,
        x_addr: u64,
        out_addr: u64,
        nrows: u32,
        nb: u32,
    }

    #[repr(C)]
    struct PcIq2sFfnGu {
        wg_addr: u64,
        wu_addr: u64,
        grid_addr: u64,
        x_addr: u64,
        out_addr: u64,
        nrows: u32,
        nb: u32,
        is_gelu: u32,
    }

    #[repr(C)]
    struct PcQ4k {
        w_addr: u64,
        x_addr: u64,
        out_addr: u64,
        nrows: u32,
        nb: u32,
        pad: u32,
    }

    #[repr(C)]
    struct PcQ4kBatch {
        w_addr: u64,
        x_addr: u64,
        out_addr: u64,
        nrows: u32,
        nb: u32,
        batch: u32,
        x_stride_v4: u32,
    }

    #[repr(C)]
    struct PcIq2sBatch {
        w_addr: u64,
        grid_addr: u64,
        x_addr: u64,
        out_addr: u64,
        nrows: u32,
        nb: u32,
        batch: u32,
        x_stride_v4: u32,
    }

    #[allow(non_snake_case, dead_code)]
    struct VkFn {
        _lib: *mut c_void,
        vkCreateInstance: unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult,
        vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
        vkEnumeratePhysicalDevices: unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
        vkGetPhysicalDeviceFeatures2: unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2),
        vkGetPhysicalDeviceMemoryProperties: unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
        vkCreateDevice: unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult,
        vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
        vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
        vkGetDeviceProcAddr: unsafe extern "C" fn(VkDevice, *const u8) -> *const c_void,
        vkCreateBuffer: unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult,
        vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
        vkGetBufferMemoryRequirements: unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
        vkAllocateMemory: unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult,
        vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
        vkBindBufferMemory: unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
        vkMapMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult,
        vkUnmapMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
        vkCreateShaderModule: unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult,
        vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
        vkCreatePipelineLayout: unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult,
        vkDestroyPipelineLayout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
        vkCreateComputePipelines: unsafe extern "C" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult,
        vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
        vkCreateCommandPool: unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult,
        vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
        vkAllocateCommandBuffers: unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult,
        vkResetCommandBuffer: unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult,
        vkBeginCommandBuffer: unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
        vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
        vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
        vkCmdPushConstants: unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
        vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
        vkCreateFence: unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult,
        vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
        vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
        vkWaitForFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
        vkQueueSubmit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
        vkQueueWaitIdle: unsafe extern "C" fn(VkQueue) -> VkResult,
        vkGetBufferDeviceAddress: unsafe extern "C" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress,
    }

    unsafe fn sym<T>(lib: *mut c_void, name: &[u8]) -> Option<T> {
        let p = libc::dlsym(lib, name.as_ptr() as *const libc::c_char);
        if p.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&p))
        }
    }

    struct VkBuf {
        buf: VkBuffer,
        mem: VkDeviceMemory,
        addr: VkDeviceAddress,
        ptr: *mut u8,
        size: usize,
    }

    /// Descriptor of a repacked GPU weight slice (covers rows `0..nrows` of a matrix).
    #[derive(Clone, Copy, Debug)]
    pub struct VkMatrixSlice {
        pub addr: u64,
        pub nrows: usize,
        pub nb: usize,
        pub ggml_type: GgmlType,
    }

    pub struct VulkanHybrid {
        vk: VkFn,
        inst: VkInstance,
        dev: VkDevice,
        queue: VkQueue,
        mem_type_coherent: u32,
        pl_iq2s: VkPipelineLayout,
        p_iq2s: VkPipeline,
        pl_ffn: VkPipelineLayout,
        p_ffn: VkPipeline,
        pl_q4k: VkPipelineLayout,
        p_q4k: VkPipeline,
        pl_iq2s_batch: VkPipelineLayout,
        p_iq2s_batch: VkPipeline,
        pl_q4k_batch: VkPipelineLayout,
        p_q4k_batch: VkPipeline,
        cpool: VkCommandPool,
        cb: VkCommandBuffer,
        fence: VkFence,
        grid_buf: VkBuf,
        x_buf: VkBuf,
        out_buf: VkBuf,
        slabs: Vec<VkBuf>,
        shadow_ranges: Vec<(usize, usize)>,
        file_fd: i32,
        mmap_base: usize,
        submit_lock: Mutex<()>,
        pub total_gpu_bytes: usize,
    }

    unsafe impl Send for VulkanHybrid {}
    unsafe impl Sync for VulkanHybrid {}

    impl VulkanHybrid {
        /// Probe and initialize Vulkan 1.2+ BDA compute backend on Android.
        /// Returns `None` cleanly if Vulkan BDA + coherent unified memory is unsupported or disabled.
        pub fn try_new(max_x_f32: usize, max_out_f32: usize, file_fd: i32, mmap_base: usize) -> Option<Self> {
            let split = split_ratio();
            if split <= 0.0 {
                return None;
            }
            unsafe { Self::try_new_inner(max_x_f32, max_out_f32, file_fd, mmap_base) }
        }

        unsafe fn try_new_inner(max_x_f32: usize, max_out_f32: usize, file_fd: i32, mmap_base: usize) -> Option<Self> {
            let lib = libc::dlopen(b"libvulkan.so\0".as_ptr() as *const libc::c_char, libc::RTLD_NOW);
            if lib.is_null() {
                return None;
            }
            let vk_create_instance = sym(lib, b"vkCreateInstance\0")?;
            let vk_destroy_instance = sym(lib, b"vkDestroyInstance\0")?;
            let vk_enum_phys = sym(lib, b"vkEnumeratePhysicalDevices\0")?;
            let vk_get_feats2 = sym(lib, b"vkGetPhysicalDeviceFeatures2\0")?;
            let vk_get_mem_props = sym(lib, b"vkGetPhysicalDeviceMemoryProperties\0")?;
            let vk_create_device = sym(lib, b"vkCreateDevice\0")?;
            let vk_destroy_device = sym(lib, b"vkDestroyDevice\0")?;
            let vk_get_queue = sym(lib, b"vkGetDeviceQueue\0")?;
            let vk_get_dev_proc: unsafe extern "C" fn(VkDevice, *const u8) -> *const c_void =
                sym(lib, b"vkGetDeviceProcAddr\0")?;

            let app = VkApplicationInfo {
                s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                p_next: ptr::null(),
                p_application_name: b"Hako\0".as_ptr(),
                application_version: 1,
                p_engine_name: b"PocketRS\0".as_ptr(),
                engine_version: 1,
                api_version: VK_API_VERSION_1_3,
            };
            let ici = VkInstanceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                p_application_info: &app,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
            };
            let mut inst: VkInstance = ptr::null_mut();
            let mut app_mut = app;
            if (vk_create_instance as unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult)(&ici, ptr::null(), &mut inst) != VK_SUCCESS {
                app_mut.api_version = VK_API_VERSION_1_2;
                let ici2 = VkInstanceCreateInfo { p_application_info: &app_mut, ..ici };
                if (vk_create_instance as unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult)(&ici2, ptr::null(), &mut inst) != VK_SUCCESS {
                    return None;
                }
            }

            let mut n_devs: u32 = 0;
            let enum_fn: unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult = vk_enum_phys;
            if enum_fn(inst, &mut n_devs, ptr::null_mut()) != VK_SUCCESS || n_devs == 0 {
                (vk_destroy_instance as unsafe extern "C" fn(VkInstance, *const c_void))(inst, ptr::null());
                return None;
            }
            let mut devs = vec![ptr::null_mut(); n_devs as usize];
            enum_fn(inst, &mut n_devs, devs.as_mut_ptr());
            let pdev = devs[0];

            // Verify required Vulkan 1.2 features: bufferDeviceAddress, storageBuffer16BitAccess, shaderInt64, shaderInt16
            let mut f12 = VkPhysicalDeviceVulkan12Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                p_next: ptr::null_mut(),
                f: [0; 47],
            };
            let mut f11 = VkPhysicalDeviceVulkan11Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                p_next: &mut f12 as *mut _ as *mut c_void,
                f: [0; 12],
            };
            let mut f2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: &mut f11 as *mut _ as *mut c_void,
                features: VkPhysicalDeviceFeatures { f: [0; 55] },
            };
            (vk_get_feats2 as unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2))(pdev, &mut f2);
            if f12.f[38] == 0 || f11.f[0] == 0 || f2.features.f[40] == 0 || f2.features.f[41] == 0 {
                (vk_destroy_instance as unsafe extern "C" fn(VkInstance, *const c_void))(inst, ptr::null());
                return None;
            }

            // Find DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type (unified phone LPDDR5X!)
            let mut mp: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            (vk_get_mem_props as unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties))(pdev, &mut mp);
            let want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let mut mem_type_coherent = None;
            for i in 0..(mp.memory_type_count as usize).min(32) {
                if (mp.memory_types[i].property_flags & want) == want {
                    mem_type_coherent = Some(i as u32);
                    break;
                }
            }
            let mem_type_coherent = match mem_type_coherent {
                Some(m) => m,
                None => {
                    (vk_destroy_instance as unsafe extern "C" fn(VkInstance, *const c_void))(inst, ptr::null());
                    return None;
                }
            };

            // Create logical device enabling only the needed features
            let mut en_f12 = VkPhysicalDeviceVulkan12Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                p_next: ptr::null_mut(),
                f: [0; 47],
            };
            en_f12.f[38] = 1; // bufferDeviceAddress
            let mut en_f11 = VkPhysicalDeviceVulkan11Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                p_next: &mut en_f12 as *mut _ as *mut c_void,
                f: [0; 12],
            };
            en_f11.f[0] = 1; // storageBuffer16BitAccess
            let mut en_f2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: &mut en_f11 as *mut _ as *mut c_void,
                features: VkPhysicalDeviceFeatures { f: [0; 55] },
            };
            en_f2.features.f[40] = 1; // shaderInt64
            en_f2.features.f[41] = 1; // shaderInt16

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: 0,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: &en_f2 as *const _ as *const c_void,
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: ptr::null(),
            };
            let mut dev: VkDevice = ptr::null_mut();
            if (vk_create_device as unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult)(pdev, &dci, ptr::null(), &mut dev) != VK_SUCCESS {
                (vk_destroy_instance as unsafe extern "C" fn(VkInstance, *const c_void))(inst, ptr::null());
                return None;
            }
            let mut queue: VkQueue = ptr::null_mut();
            (vk_get_queue as unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue))(dev, 0, 0, &mut queue);

            let pfn_bda = vk_get_dev_proc(dev, b"vkGetBufferDeviceAddress\0".as_ptr());
            if pfn_bda.is_null() {
                (vk_destroy_device as unsafe extern "C" fn(VkDevice, *const c_void))(dev, ptr::null());
                (vk_destroy_instance as unsafe extern "C" fn(VkInstance, *const c_void))(inst, ptr::null());
                return None;
            }

            let vk = VkFn {
                _lib: lib,
                vkCreateInstance: vk_create_instance,
                vkDestroyInstance: vk_destroy_instance,
                vkEnumeratePhysicalDevices: vk_enum_phys,
                vkGetPhysicalDeviceFeatures2: vk_get_feats2,
                vkGetPhysicalDeviceMemoryProperties: vk_get_mem_props,
                vkCreateDevice: vk_create_device,
                vkDestroyDevice: vk_destroy_device,
                vkGetDeviceQueue: vk_get_queue,
                vkGetDeviceProcAddr: vk_get_dev_proc,
                vkCreateBuffer: sym(lib, b"vkCreateBuffer\0")?,
                vkDestroyBuffer: sym(lib, b"vkDestroyBuffer\0")?,
                vkGetBufferMemoryRequirements: sym(lib, b"vkGetBufferMemoryRequirements\0")?,
                vkAllocateMemory: sym(lib, b"vkAllocateMemory\0")?,
                vkFreeMemory: sym(lib, b"vkFreeMemory\0")?,
                vkBindBufferMemory: sym(lib, b"vkBindBufferMemory\0")?,
                vkMapMemory: sym(lib, b"vkMapMemory\0")?,
                vkUnmapMemory: sym(lib, b"vkUnmapMemory\0")?,
                vkCreateShaderModule: sym(lib, b"vkCreateShaderModule\0")?,
                vkDestroyShaderModule: sym(lib, b"vkDestroyShaderModule\0")?,
                vkCreatePipelineLayout: sym(lib, b"vkCreatePipelineLayout\0")?,
                vkDestroyPipelineLayout: sym(lib, b"vkDestroyPipelineLayout\0")?,
                vkCreateComputePipelines: sym(lib, b"vkCreateComputePipelines\0")?,
                vkDestroyPipeline: sym(lib, b"vkDestroyPipeline\0")?,
                vkCreateCommandPool: sym(lib, b"vkCreateCommandPool\0")?,
                vkDestroyCommandPool: sym(lib, b"vkDestroyCommandPool\0")?,
                vkAllocateCommandBuffers: sym(lib, b"vkAllocateCommandBuffers\0")?,
                vkResetCommandBuffer: sym(lib, b"vkResetCommandBuffer\0")?,
                vkBeginCommandBuffer: sym(lib, b"vkBeginCommandBuffer\0")?,
                vkEndCommandBuffer: sym(lib, b"vkEndCommandBuffer\0")?,
                vkCmdBindPipeline: sym(lib, b"vkCmdBindPipeline\0")?,
                vkCmdPushConstants: sym(lib, b"vkCmdPushConstants\0")?,
                vkCmdDispatch: sym(lib, b"vkCmdDispatch\0")?,
                vkCreateFence: sym(lib, b"vkCreateFence\0")?,
                vkDestroyFence: sym(lib, b"vkDestroyFence\0")?,
                vkResetFences: sym(lib, b"vkResetFences\0")?,
                vkWaitForFences: sym(lib, b"vkWaitForFences\0")?,
                vkQueueSubmit: sym(lib, b"vkQueueSubmit\0")?,
                vkQueueWaitIdle: sym(lib, b"vkQueueWaitIdle\0")?,
                vkGetBufferDeviceAddress: std::mem::transmute(pfn_bda),
            };

            let (pl_iq2s, p_iq2s) = Self::build_pipeline(&vk, dev, IQ2S_SOA_SPV, std::mem::size_of::<PcIq2s>() as u32)?;
            let (pl_ffn, p_ffn) = Self::build_pipeline(&vk, dev, IQ2S_FFN_GU_SOA_SPV, std::mem::size_of::<PcIq2sFfnGu>() as u32)?;
            let (pl_q4k, p_q4k) = Self::build_pipeline(&vk, dev, Q4K_SOA_SPV, std::mem::size_of::<PcQ4k>() as u32)?;
            let (pl_iq2s_batch, p_iq2s_batch) = Self::build_pipeline(&vk, dev, IQ2S_SOA_BATCH_SPV, std::mem::size_of::<PcIq2sBatch>() as u32)?;
            let (pl_q4k_batch, p_q4k_batch) = Self::build_pipeline(&vk, dev, Q4K_SOA_BATCH_SPV, std::mem::size_of::<PcQ4kBatch>() as u32)?;

            let cpci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: 0,
            };
            let mut cpool: VkCommandPool = 0;
            if (vk.vkCreateCommandPool)(dev, &cpci, ptr::null(), &mut cpool) != VK_SUCCESS {
                return None;
            }
            let cbai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: cpool,
                level: 0,
                command_buffer_count: 1,
            };
            let mut cb: VkCommandBuffer = ptr::null_mut();
            if (vk.vkAllocateCommandBuffers)(dev, &cbai, &mut cb) != VK_SUCCESS {
                return None;
            }
            let fci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            if (vk.vkCreateFence)(dev, &fci, ptr::null(), &mut fence) != VK_SUCCESS {
                return None;
            }

            let grid_buf = Self::alloc_buf(&vk, dev, mem_type_coherent, 8192)?;
            ptr::copy_nonoverlapping(IQ2S_GRID.as_ptr() as *const u8, grid_buf.ptr, 8192);

            // Size x_buf for up to B=16 and out_buf for paired B=16 batched Vulkan prefill (e.g. gate+up)!
            let x_buf = Self::alloc_buf(&vk, dev, mem_type_coherent, max_x_f32.max(16384) * 16 * 4)?;
            let out_elems = (max_out_f32.max(65536)).max(max_x_f32.max(16384) * 32);
            let out_buf = Self::alloc_buf(&vk, dev, mem_type_coherent, out_elems * 4)?;

            Some(Self {
                vk,
                inst,
                dev,
                queue,
                mem_type_coherent,
                pl_iq2s,
                p_iq2s,
                pl_ffn,
                p_ffn,
                pl_q4k,
                p_q4k,
                pl_iq2s_batch,
                p_iq2s_batch,
                pl_q4k_batch,
                p_q4k_batch,
                cpool,
                cb,
                fence,
                grid_buf,
                x_buf,
                out_buf,
                slabs: Vec::new(),
                shadow_ranges: Vec::new(),
                file_fd,
                mmap_base,
                submit_lock: Mutex::new(()),
                total_gpu_bytes: 0,
            })
        }

        unsafe fn build_pipeline(
            vk: &VkFn,
            dev: VkDevice,
            spv_bytes: &[u8],
            pc_size: u32,
        ) -> Option<(VkPipelineLayout, VkPipeline)> {
            let mut words = vec![0u32; spv_bytes.len() / 4];
            ptr::copy_nonoverlapping(spv_bytes.as_ptr(), words.as_mut_ptr() as *mut u8, words.len() * 4);
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: words.len() * 4,
                p_code: words.as_ptr(),
            };
            let mut sm: VkShaderModule = 0;
            if (vk.vkCreateShaderModule)(dev, &smci, ptr::null(), &mut sm) != VK_SUCCESS {
                return None;
            }
            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: pc_size,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 0,
                p_set_layouts: ptr::null(),
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut pl: VkPipelineLayout = 0;
            if (vk.vkCreatePipelineLayout)(dev, &plci, ptr::null(), &mut pl) != VK_SUCCESS {
                (vk.vkDestroyShaderModule)(dev, sm, ptr::null());
                return None;
            }
            let cpci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: sm,
                    p_name: b"main\0".as_ptr(),
                    p_specialization_info: ptr::null(),
                },
                layout: pl,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = 0;
            let rc = (vk.vkCreateComputePipelines)(dev, 0, 1, &cpci, ptr::null(), &mut pipe);
            (vk.vkDestroyShaderModule)(dev, sm, ptr::null());
            if rc != VK_SUCCESS {
                (vk.vkDestroyPipelineLayout)(dev, pl, ptr::null());
                return None;
            }
            Some((pl, pipe))
        }

        unsafe fn alloc_buf(vk: &VkFn, dev: VkDevice, mem_type: u32, size: usize) -> Option<VkBuf> {
            let aligned_size = (size + 255) & !255;
            let bci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: aligned_size as VkDeviceSize,
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buf: VkBuffer = 0;
            if (vk.vkCreateBuffer)(dev, &bci, ptr::null(), &mut buf) != VK_SUCCESS {
                return None;
            }
            let mut req: VkMemoryRequirements = std::mem::zeroed();
            (vk.vkGetBufferMemoryRequirements)(dev, buf, &mut req);
            let afi = VkMemoryAllocateFlagsInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                p_next: ptr::null(),
                flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
                device_mask: 0,
            };
            let mai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: &afi as *const _ as *const c_void,
                allocation_size: req.size,
                memory_type_index: mem_type,
            };
            let mut mem: VkDeviceMemory = 0;
            if (vk.vkAllocateMemory)(dev, &mai, ptr::null(), &mut mem) != VK_SUCCESS {
                (vk.vkDestroyBuffer)(dev, buf, ptr::null());
                return None;
            }
            if (vk.vkBindBufferMemory)(dev, buf, mem, 0) != VK_SUCCESS {
                (vk.vkFreeMemory)(dev, mem, ptr::null());
                (vk.vkDestroyBuffer)(dev, buf, ptr::null());
                return None;
            }
            let ai = VkBufferDeviceAddressInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                p_next: ptr::null(),
                buffer: buf,
            };
            let addr = (vk.vkGetBufferDeviceAddress)(dev, &ai);
            let mut mapped: *mut c_void = ptr::null_mut();
            if (vk.vkMapMemory)(dev, mem, 0, aligned_size as VkDeviceSize, 0, &mut mapped) != VK_SUCCESS {
                (vk.vkFreeMemory)(dev, mem, ptr::null());
                (vk.vkDestroyBuffer)(dev, buf, ptr::null());
                return None;
            }
            Some(VkBuf {
                buf,
                mem,
                addr,
                ptr: mapped as *mut u8,
                size: aligned_size,
            })
        }

        /// Upload a list of `(ggml_type, src_bytes_full_matrix, gpu_nrows, nb)` into ONE slab buffer,
        /// repacking each matrix's first `gpu_nrows` (multiple of 128) into zero-overhead 128-row SoA
        /// in parallel across CPU cores, and immediately releasing the CPU mmap pages via MADV_PAGEOUT.
        pub fn upload_slab(
            &mut self,
            items: &[(GgmlType, &[u8], usize, usize)],
        ) -> Option<Vec<VkMatrixSlice>> {
            let mut offsets = Vec::with_capacity(items.len());
            let mut total = 0usize;
            for &(t, _src, nrows, nb) in items {
                let bytes = match t {
                    GgmlType::IQ2S => nrows * nb * 82,
                    GgmlType::Q4K => nrows * nb * 144,
                    _ => return None,
                };
                debug_assert_eq!(nrows % 128, 0);
                let aligned_off = (total + 255) & !255;
                offsets.push((aligned_off, bytes));
                total = aligned_off + bytes;
            }
            if total == 0 {
                return Some(Vec::new());
            }
            let slab = unsafe { Self::alloc_buf(&self.vk, self.dev, self.mem_type_coherent, total)? };
            let mut out = Vec::with_capacity(items.len());
            for (i, &(t, src, nrows, nb)) in items.iter().enumerate() {
                let (off, bytes) = offsets[i];
                let dst = unsafe { std::slice::from_raw_parts_mut(slab.ptr.add(off), bytes) };
                match t {
                    GgmlType::IQ2S => repack_iq2_s_soa(src, dst, nrows, nb),
                    GgmlType::Q4K => repack_q4_k_soa(src, dst, nrows, nb),
                    _ => unreachable!(),
                }
                // Release CPU page-cache duplicate immediately so total phone RAM stays flat!
                release_mmap_pages(self.file_fd, self.mmap_base, src.as_ptr(), bytes);
                self.shadow_ranges.push((src.as_ptr() as usize, bytes));
                out.push(VkMatrixSlice {
                    addr: slab.addr + off as u64,
                    nrows,
                    nb,
                    ggml_type: t,
                });
            }
            self.total_gpu_bytes += slab.size;
            self.slabs.push(slab);
            Some(out)
        }

        /// Submit a single `IQ2_S` or `Q4_K` GPU matvec asynchronously.
        pub fn submit_matvec(&self, m: &VkMatrixSlice, x: &[f32]) {
            let _g = self.submit_lock.lock().unwrap();
            unsafe {
                ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.ptr, x.len() * 4);
                (self.vk.vkResetFences)(self.dev, 1, &self.fence);
                (self.vk.vkResetCommandBuffer)(self.cb, 0);
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk.vkBeginCommandBuffer)(self.cb, &bi);
                match m.ggml_type {
                    GgmlType::IQ2S => {
                        (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_iq2s);
                        let pc = PcIq2s {
                            w_addr: m.addr,
                            grid_addr: self.grid_buf.addr,
                            x_addr: self.x_buf.addr,
                            out_addr: self.out_buf.addr,
                            nrows: m.nrows as u32,
                            nb: m.nb as u32,
                        };
                        (self.vk.vkCmdPushConstants)(
                            self.cb,
                            self.pl_iq2s,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<PcIq2s>() as u32,
                            &pc as *const _ as *const c_void,
                        );
                    }
                    GgmlType::Q4K => {
                        (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_q4k);
                        let pc = PcQ4k {
                            w_addr: m.addr,
                            x_addr: self.x_buf.addr,
                            out_addr: self.out_buf.addr,
                            nrows: m.nrows as u32,
                            nb: m.nb as u32,
                            pad: 0,
                        };
                        (self.vk.vkCmdPushConstants)(
                            self.cb,
                            self.pl_q4k,
                            VK_SHADER_STAGE_COMPUTE_BIT,
                            0,
                            std::mem::size_of::<PcQ4k>() as u32,
                            &pc as *const _ as *const c_void,
                        );
                    }
                    _ => unreachable!(),
                }
                (self.vk.vkCmdDispatch)(self.cb, (m.nrows / 128) as u32, 1, 1);
                (self.vk.vkEndCommandBuffer)(self.cb);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cb,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                (self.vk.vkQueueSubmit)(self.queue, 1, &si, self.fence);
            }
        }

        /// Submit fused FFN `gate + up + SwiGLU/GeGLU` (`IQ2_S`) asynchronously.
        pub fn submit_ffn_gu(&self, wg: &VkMatrixSlice, wu: &VkMatrixSlice, x: &[f32], is_gelu: bool) {
            let _g = self.submit_lock.lock().unwrap();
            unsafe {
                ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.ptr, x.len() * 4);
                (self.vk.vkResetFences)(self.dev, 1, &self.fence);
                (self.vk.vkResetCommandBuffer)(self.cb, 0);
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk.vkBeginCommandBuffer)(self.cb, &bi);
                (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_ffn);
                let pc = PcIq2sFfnGu {
                    wg_addr: wg.addr,
                    wu_addr: wu.addr,
                    grid_addr: self.grid_buf.addr,
                    x_addr: self.x_buf.addr,
                    out_addr: self.out_buf.addr,
                    nrows: wg.nrows as u32,
                    nb: wg.nb as u32,
                    is_gelu: if is_gelu { 1 } else { 0 },
                };
                (self.vk.vkCmdPushConstants)(
                    self.cb,
                    self.pl_ffn,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<PcIq2sFfnGu>() as u32,
                    &pc as *const _ as *const c_void,
                );
                (self.vk.vkCmdDispatch)(self.cb, (wg.nrows / 128) as u32, 1, 1);
                (self.vk.vkEndCommandBuffer)(self.cb);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cb,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                (self.vk.vkQueueSubmit)(self.queue, 1, &si, self.fence);
            }
        }

        /// Submit TWO matvecs sharing `x` (e.g. `wq` + `attn_gate`) in ONE single `vkQueueSubmit`.
        pub fn submit_pair_same_x(&self, m1: &VkMatrixSlice, m2: Option<&VkMatrixSlice>, x: &[f32]) {
            let _g = self.submit_lock.lock().unwrap();
            unsafe {
                ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.ptr, x.len() * 4);
                (self.vk.vkResetFences)(self.dev, 1, &self.fence);
                (self.vk.vkResetCommandBuffer)(self.cb, 0);
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk.vkBeginCommandBuffer)(self.cb, &bi);
                self.record_one(m1, self.out_buf.addr);
                if let Some(m2) = m2 {
                    self.record_one(m2, self.out_buf.addr + (m1.nrows * 4) as u64);
                }
                (self.vk.vkEndCommandBuffer)(self.cb);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cb,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                (self.vk.vkQueueSubmit)(self.queue, 1, &si, self.fence);
            }
        }

        unsafe fn record_one(&self, m: &VkMatrixSlice, out_addr: u64) {
            match m.ggml_type {
                GgmlType::IQ2S => {
                    (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_iq2s);
                    let pc = PcIq2s {
                        w_addr: m.addr,
                        grid_addr: self.grid_buf.addr,
                        x_addr: self.x_buf.addr,
                        out_addr,
                        nrows: m.nrows as u32,
                        nb: m.nb as u32,
                    };
                    (self.vk.vkCmdPushConstants)(
                        self.cb,
                        self.pl_iq2s,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<PcIq2s>() as u32,
                        &pc as *const _ as *const c_void,
                    );
                }
                GgmlType::Q4K => {
                    (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_q4k);
                    let pc = PcQ4k {
                        w_addr: m.addr,
                        x_addr: self.x_buf.addr,
                        out_addr,
                        nrows: m.nrows as u32,
                        nb: m.nb as u32,
                        pad: 0,
                    };
                    (self.vk.vkCmdPushConstants)(
                        self.cb,
                        self.pl_q4k,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<PcQ4k>() as u32,
                        &pc as *const _ as *const c_void,
                    );
                }
                _ => unreachable!(),
            }
            (self.vk.vkCmdDispatch)(self.cb, (m.nrows / 128) as u32, 1, 1);
        }

        /// Re-evict CPU mmap page-cache duplicates of GPU-owned weight slices (e.g. after CPU prefill).
        pub fn release_shadow_pages(&self) {
            for &(ptr, len) in &self.shadow_ranges {
                release_mmap_pages(self.file_fd, self.mmap_base, ptr as *const u8, len);
            }
        }

        unsafe fn record_matmat_one(&self, m: &VkMatrixSlice, ncols: usize, batch: usize, out_addr: u64) {
            match m.ggml_type {
                GgmlType::IQ2S => {
                    (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_iq2s_batch);
                    let pc = PcIq2sBatch {
                        w_addr: m.addr,
                        grid_addr: self.grid_buf.addr,
                        x_addr: self.x_buf.addr,
                        out_addr,
                        nrows: m.nrows as u32,
                        nb: m.nb as u32,
                        batch: batch as u32,
                        x_stride_v4: (ncols / 4) as u32,
                    };
                    (self.vk.vkCmdPushConstants)(
                        self.cb,
                        self.pl_iq2s_batch,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<PcIq2sBatch>() as u32,
                        &pc as *const _ as *const c_void,
                    );
                }
                GgmlType::Q4K => {
                    (self.vk.vkCmdBindPipeline)(self.cb, VK_PIPELINE_BIND_POINT_COMPUTE, self.p_q4k_batch);
                    let pc = PcQ4kBatch {
                        w_addr: m.addr,
                        x_addr: self.x_buf.addr,
                        out_addr,
                        nrows: m.nrows as u32,
                        nb: m.nb as u32,
                        batch: batch as u32,
                        x_stride_v4: (ncols / 4) as u32,
                    };
                    (self.vk.vkCmdPushConstants)(
                        self.cb,
                        self.pl_q4k_batch,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<PcQ4kBatch>() as u32,
                        &pc as *const _ as *const c_void,
                    );
                }
                _ => unreachable!(),
            }
            let groups_y = ((batch + 7) / 8) as u32;
            (self.vk.vkCmdDispatch)(self.cb, (m.nrows / 128) as u32, groups_y, 1);
        }

        /// Submit a batched `IQ2_S` or `Q4_K` GPU prefill matmat asynchronously.
        /// Returns `false` if buffers are too small or unsupported quant (caller falls back to CPU).
        pub fn submit_matmat(&self, m: &VkMatrixSlice, ncols: usize, batch: usize, xs: &[f32]) -> bool {
            if batch == 0 || ncols % 4 != 0 || m.nrows == 0 || m.nrows % 128 != 0 {
                return false;
            }
            if !matches!(m.ggml_type, GgmlType::IQ2S | GgmlType::Q4K) {
                return false;
            }
            let x_bytes = xs.len() * 4;
            let out_bytes = batch * m.nrows * 4;
            if x_bytes > self.x_buf.size || out_bytes > self.out_buf.size {
                return false;
            }
            let _g = self.submit_lock.lock().unwrap();
            unsafe {
                ptr::copy_nonoverlapping(xs.as_ptr() as *const u8, self.x_buf.ptr, x_bytes);
                (self.vk.vkResetFences)(self.dev, 1, &self.fence);
                (self.vk.vkResetCommandBuffer)(self.cb, 0);
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk.vkBeginCommandBuffer)(self.cb, &bi);
                self.record_matmat_one(m, ncols, batch, self.out_buf.addr);
                (self.vk.vkEndCommandBuffer)(self.cb);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cb,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                (self.vk.vkQueueSubmit)(self.queue, 1, &si, self.fence);
            }
            true
        }

        /// Submit TWO batched GPU prefill matmats sharing `xs` (e.g. `w_gate` + `w_up`, `wk` + `wv`,
        /// or `wq` + `attn_gate`) in ONE `vkQueueSubmit` with a single `x_buf` copy and single fence.
        pub fn submit_matmat_pair(
            &self,
            m1: &VkMatrixSlice,
            m2: &VkMatrixSlice,
            ncols: usize,
            batch: usize,
            xs: &[f32],
        ) -> bool {
            if batch == 0
                || ncols % 4 != 0
                || m1.nrows == 0
                || m1.nrows % 128 != 0
                || m2.nrows == 0
                || m2.nrows % 128 != 0
            {
                return false;
            }
            if !matches!(m1.ggml_type, GgmlType::IQ2S | GgmlType::Q4K)
                || !matches!(m2.ggml_type, GgmlType::IQ2S | GgmlType::Q4K)
            {
                return false;
            }
            let x_bytes = xs.len() * 4;
            let out1_bytes = batch * m1.nrows * 4;
            let out2_bytes = batch * m2.nrows * 4;
            if x_bytes > self.x_buf.size || out1_bytes + out2_bytes > self.out_buf.size {
                return false;
            }
            let _g = self.submit_lock.lock().unwrap();
            unsafe {
                ptr::copy_nonoverlapping(xs.as_ptr() as *const u8, self.x_buf.ptr, x_bytes);
                (self.vk.vkResetFences)(self.dev, 1, &self.fence);
                (self.vk.vkResetCommandBuffer)(self.cb, 0);
                let bi = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                (self.vk.vkBeginCommandBuffer)(self.cb, &bi);
                self.record_matmat_one(m1, ncols, batch, self.out_buf.addr);
                self.record_matmat_one(m2, ncols, batch, self.out_buf.addr + out1_bytes as u64);
                (self.vk.vkEndCommandBuffer)(self.cb);
                let si = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.cb,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                (self.vk.vkQueueSubmit)(self.queue, 1, &si, self.fence);
            }
            true
        }

        /// Wait for a paired batched GPU prefill matmat and scatter both outputs into `[batch, full_nrows]`.
        #[allow(clippy::too_many_arguments)]
        pub fn wait_and_copy_matmat_pair(
            &self,
            gpu_nrows1: usize,
            full_nrows1: usize,
            outs1: &mut [f32],
            gpu_nrows2: usize,
            full_nrows2: usize,
            outs2: &mut [f32],
            batch: usize,
        ) -> u64 {
            let _g = self.submit_lock.lock().unwrap();
            let t0 = std::time::Instant::now();
            unsafe {
                (self.vk.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX);
                let wait_ns = t0.elapsed().as_nanos() as u64;
                let base1 = self.out_buf.ptr as *const f32;
                let base2 = base1.add(batch * gpu_nrows1);
                for t in 0..batch {
                    ptr::copy_nonoverlapping(
                        base1.add(t * gpu_nrows1),
                        outs1.as_mut_ptr().add(t * full_nrows1),
                        gpu_nrows1,
                    );
                    ptr::copy_nonoverlapping(
                        base2.add(t * gpu_nrows2),
                        outs2.as_mut_ptr().add(t * full_nrows2),
                        gpu_nrows2,
                    );
                }
                wait_ns
            }
        }

        /// Wait for batched GPU prefill matmat and scatter `gpu_nrows` per token into `[batch, full_nrows]`.
        pub fn wait_and_copy_matmat(
            &self,
            gpu_nrows: usize,
            full_nrows: usize,
            batch: usize,
            outs: &mut [f32],
        ) -> u64 {
            let _g = self.submit_lock.lock().unwrap();
            let t0 = std::time::Instant::now();
            unsafe {
                (self.vk.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX);
                let wait_ns = t0.elapsed().as_nanos() as u64;
                let base = self.out_buf.ptr as *const f32;
                for t in 0..batch {
                    ptr::copy_nonoverlapping(
                        base.add(t * gpu_nrows),
                        outs.as_mut_ptr().add(t * full_nrows),
                        gpu_nrows,
                    );
                }
                wait_ns
            }
        }

        /// Wait for the in-flight GPU dispatch and copy `dst.len()` f32 outputs into `dst`.
        /// Returns nanoseconds spent waiting on the GPU fence (0 if GPU finished before CPU!).
        pub fn wait_and_copy(&self, dst: &mut [f32]) -> u64 {
            let _g = self.submit_lock.lock().unwrap();
            let t0 = std::time::Instant::now();
            unsafe {
                (self.vk.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX);
                let wait_ns = t0.elapsed().as_nanos() as u64;
                ptr::copy_nonoverlapping(self.out_buf.ptr as *const f32, dst.as_mut_ptr(), dst.len());
                wait_ns
            }
        }

        /// Wait for an in-flight paired dispatch and copy outputs into `dst1` and optional `dst2`.
        pub fn wait_and_copy_pair(&self, dst1: &mut [f32], dst2: Option<&mut [f32]>) -> u64 {
            let _g = self.submit_lock.lock().unwrap();
            let t0 = std::time::Instant::now();
            unsafe {
                (self.vk.vkWaitForFences)(self.dev, 1, &self.fence, 1, u64::MAX);
                let wait_ns = t0.elapsed().as_nanos() as u64;
                let base = self.out_buf.ptr as *const f32;
                ptr::copy_nonoverlapping(base, dst1.as_mut_ptr(), dst1.len());
                if let Some(d2) = dst2 {
                    ptr::copy_nonoverlapping(base.add(dst1.len()), d2.as_mut_ptr(), d2.len());
                }
                wait_ns
            }
        }
    }

    impl Drop for VulkanHybrid {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.vk.vkQueueWaitIdle)(self.queue);
                for s in self.slabs.drain(..) {
                    (self.vk.vkUnmapMemory)(self.dev, s.mem);
                    (self.vk.vkDestroyBuffer)(self.dev, s.buf, ptr::null());
                    (self.vk.vkFreeMemory)(self.dev, s.mem, ptr::null());
                }
                for b in [&self.grid_buf, &self.x_buf, &self.out_buf] {
                    (self.vk.vkUnmapMemory)(self.dev, b.mem);
                    (self.vk.vkDestroyBuffer)(self.dev, b.buf, ptr::null());
                    (self.vk.vkFreeMemory)(self.dev, b.mem, ptr::null());
                }
                (self.vk.vkDestroyFence)(self.dev, self.fence, ptr::null());
                (self.vk.vkDestroyCommandPool)(self.dev, self.cpool, ptr::null());
                (self.vk.vkDestroyPipeline)(self.dev, self.p_iq2s, ptr::null());
                (self.vk.vkDestroyPipelineLayout)(self.dev, self.pl_iq2s, ptr::null());
                (self.vk.vkDestroyPipeline)(self.dev, self.p_ffn, ptr::null());
                (self.vk.vkDestroyPipelineLayout)(self.dev, self.pl_ffn, ptr::null());
                (self.vk.vkDestroyPipeline)(self.dev, self.p_q4k, ptr::null());
                (self.vk.vkDestroyPipelineLayout)(self.dev, self.pl_q4k, ptr::null());
                (self.vk.vkDestroyPipeline)(self.dev, self.p_iq2s_batch, ptr::null());
                (self.vk.vkDestroyPipelineLayout)(self.dev, self.pl_iq2s_batch, ptr::null());
                (self.vk.vkDestroyPipeline)(self.dev, self.p_q4k_batch, ptr::null());
                (self.vk.vkDestroyPipelineLayout)(self.dev, self.pl_q4k_batch, ptr::null());
                (self.vk.vkDestroyDevice)(self.dev, ptr::null());
                (self.vk.vkDestroyInstance)(self.inst, ptr::null());
            }
        }
    }

    pub fn split_ratio() -> f32 {
        std::env::var("POCKET_VK_SPLIT")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.50)
            .clamp(0.0, 1.0)
    }

    /// Unmap PTEs (MADV_DONTNEED) then evict clean file page-cache pages (POSIX_FADV_DONTNEED)
    /// so Linux immediately returns physical RAM to MemFree without double-caching GPU slices.
    fn release_mmap_pages(file_fd: i32, mmap_base: usize, ptr: *const u8, len: usize) {
        const PAGE: usize = 4096;
        let start = ((ptr as usize) + PAGE - 1) & !(PAGE - 1);
        let end = (ptr as usize + len) & !(PAGE - 1);
        if end > start {
            let span = end - start;
            unsafe {
                libc::madvise(start as *mut c_void, span, libc::MADV_DONTNEED);
                if file_fd >= 0 && start >= mmap_base {
                    let file_off = (start - mmap_base) as libc::off64_t;
                    libc::posix_fadvise64(file_fd, file_off, span as libc::off64_t, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
    }

    /// Parallel 128-row Structure-of-Arrays repack for `IQ2_S` (exact 82 B/block, 0 padding).
    fn repack_iq2_s_soa(src: &[u8], dst: &mut [u8], nrows: usize, nb: usize) {
        let ngrp = nrows / 128;
        let row_bytes = nb * 82;
        let dst_p = dst.as_mut_ptr() as usize;
        let src_p = src.as_ptr() as usize;
        pool::parallel_for_range(ngrp, 1, 1, |g_start, g_end| {
            let sbase = src_p as *const u8;
            let dbase = dst_p as *mut u8;
            for g in g_start..g_end {
                let row0 = g * 128;
                for b in 0..nb {
                    let blk_off = (g * nb + b) * 10_496;
                    unsafe {
                        let d_blk = dbase.add(blk_off);
                        for lane in 0..128usize {
                            let s = sbase.add((row0 + lane) * row_bytes + b * 82);
                            // d (u16)
                            ptr::copy_nonoverlapping(s, d_blk.add(lane * 2), 2);
                            for ib in 0..8usize {
                                let ib_dst = d_blk.add(256 + ib * 1280);
                                // qs (u32) + signs (u32) -> uvec2
                                ptr::copy_nonoverlapping(s.add(2 + ib * 4), ib_dst.add(lane * 8), 4);
                                ptr::copy_nonoverlapping(s.add(34 + ib * 4), ib_dst.add(lane * 8 + 4), 4);
                                // qh (u8) + scales (u8) -> u16
                                *ib_dst.add(1024 + lane * 2) = *s.add(66 + ib);
                                *ib_dst.add(1024 + lane * 2 + 1) = *s.add(74 + ib);
                            }
                        }
                    }
                }
            }
        });
    }

    /// Parallel 128-row Structure-of-Arrays repack for `Q4_K` (exact 144 B/block, 9x uvec4/row).
    fn repack_q4_k_soa(src: &[u8], dst: &mut [u8], nrows: usize, nb: usize) {
        let ngrp = nrows / 128;
        let row_bytes = nb * 144;
        let dst_p = dst.as_mut_ptr() as usize;
        let src_p = src.as_ptr() as usize;
        pool::parallel_for_range(ngrp, 1, 1, |g_start, g_end| {
            let sbase = src_p as *const u8;
            let dbase = dst_p as *mut u8;
            for g in g_start..g_end {
                let row0 = g * 128;
                for b in 0..nb {
                    let blk_off = (g * nb + b) * 18_432;
                    unsafe {
                        let d_blk = dbase.add(blk_off);
                        for lane in 0..128usize {
                            let s = sbase.add((row0 + lane) * row_bytes + b * 144);
                            for u4 in 0..9usize {
                                ptr::copy_nonoverlapping(
                                    s.add(u4 * 16),
                                    d_blk.add(u4 * 2048 + lane * 16),
                                    16,
                                );
                            }
                        }
                    }
                }
            }
        });
    }
}

#[cfg(not(target_os = "android"))]
mod imp {
    use crate::gguf::GgmlType;

    #[derive(Clone, Copy, Debug)]
    pub struct VkMatrixSlice {
        pub addr: u64,
        pub nrows: usize,
        pub nb: usize,
        pub ggml_type: GgmlType,
    }

    pub struct VulkanHybrid {
        pub total_gpu_bytes: usize,
    }

    impl VulkanHybrid {
        pub fn try_new(_max_x_f32: usize, _max_out_f32: usize, _file_fd: i32, _mmap_base: usize) -> Option<Self> {
            None
        }
        pub fn upload_slab(&mut self, _items: &[(GgmlType, &[u8], usize, usize)]) -> Option<Vec<VkMatrixSlice>> {
            None
        }
        pub fn submit_matvec(&self, _m: &VkMatrixSlice, _x: &[f32]) {}
        pub fn submit_ffn_gu(&self, _wg: &VkMatrixSlice, _wu: &VkMatrixSlice, _x: &[f32], _is_gelu: bool) {}
        pub fn submit_pair_same_x(&self, _m1: &VkMatrixSlice, _m2: Option<&VkMatrixSlice>, _x: &[f32]) {}
        pub fn submit_matmat(&self, _m: &VkMatrixSlice, _ncols: usize, _batch: usize, _xs: &[f32]) -> bool { false }
        pub fn submit_matmat_pair(&self, _m1: &VkMatrixSlice, _m2: &VkMatrixSlice, _ncols: usize, _batch: usize, _xs: &[f32]) -> bool { false }
        pub fn wait_and_copy_matmat(&self, _gpu_nrows: usize, _full_nrows: usize, _batch: usize, _outs: &mut [f32]) -> u64 { 0 }
        #[allow(clippy::too_many_arguments)]
        pub fn wait_and_copy_matmat_pair(
            &self,
            _gpu_nrows1: usize,
            _full_nrows1: usize,
            _outs1: &mut [f32],
            _gpu_nrows2: usize,
            _full_nrows2: usize,
            _outs2: &mut [f32],
            _batch: usize,
        ) -> u64 { 0 }
        pub fn release_shadow_pages(&self) {}
        pub fn wait_and_copy(&self, _dst: &mut [f32]) -> u64 { 0 }
        pub fn wait_and_copy_pair(&self, _dst1: &mut [f32], _dst2: Option<&mut [f32]>) -> u64 { 0 }
    }

    pub fn split_ratio() -> f32 {
        0.0
    }
}

pub use imp::{split_ratio, VkMatrixSlice, VulkanHybrid};
