// JACCL-Fast v3 — Ultra-Fast RDMA Core Implementation
#include <dlfcn.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <sstream>
#include <system_error>

#include "jaccl/rdma.h"

#define LOAD_SYMBOL(symbol, variable)                               \
  {                                                                 \
    variable = (decltype(variable))dlsym(librdma_handle_, #symbol); \
    char* error = dlerror();                                        \
    if (error != nullptr) {                                         \
      std::cerr << IBV_TAG << " " << error << std::endl;            \
      librdma_handle_ = nullptr;                                    \
      return;                                                       \
    }                                                               \
  }

namespace {

void* page_aligned_alloc(size_t num_bytes) {
  static size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  if (num_bytes == 0) return nullptr;
  // Round up to page boundary for clean IOMMU/DMA mapping
  size_t aligned = (num_bytes + page_size - 1) & ~(page_size - 1);
  void* buf = nullptr;
  if (posix_memalign(&buf, page_size, aligned) != 0) {
    return nullptr;
  }
  // Pre-fault pages so RDMA registration and first collective have zero page-fault jitter
  std::memset(buf, 0, aligned);
  return buf;
}

ibv_mtu mtu_from_bytes(int bytes) {
  if (bytes >= 4096) return IBV_MTU_4096;
  if (bytes >= 2048) return IBV_MTU_2048;
  if (bytes >= 1024) return IBV_MTU_1024;
  if (bytes >= 512) return IBV_MTU_512;
  return IBV_MTU_256;
}

} // namespace

namespace jaccl {

const FastTransportTuning& transport_tuning() {
  static FastTransportTuning tuning = []() {
    FastTransportTuning t;
    if (const char* s = std::getenv("JACCL_MAX_INLINE")) {
      int v = std::atoi(s);
      t.max_inline_bytes = (v >= 0 && v <= 4096) ? static_cast<uint32_t>(v) : 256u;
    }
    if (const char* s = std::getenv("JACCL_PREPOST_DEPTH")) {
      int v = std::atoi(s);
      t.prepost_depth = std::clamp(v, 0, 16);
    }
    if (const char* s = std::getenv("JACCL_SLOT_BYTES")) {
      long v = std::atol(s);
      if (v >= 4096 && v <= 4 * 1024 * 1024) {
        t.slot_bytes = static_cast<size_t>(v);
      }
    }
    if (const char* s = std::getenv("JACCL_SCATTER_THRESHOLD")) {
      long v = std::atol(s);
      if (v >= 4096) t.scatter_threshold = static_cast<size_t>(v);
    }
    if (const char* s = std::getenv("JACCL_PATH_MTU")) {
      t.forced_mtu = std::atoi(s);
    }
    if (const char* s = std::getenv("JACCL_GID_INDEX")) {
      t.forced_gid_index = std::atoi(s);
    }
    // Apple librdma enforces a ~3.5 MiB total posted RQ bytes cap per QP;
    // clamp prepost_depth * slot_bytes <= 3.0 MiB so ibv_post_recv never hits ENOMEM.
    constexpr size_t kAppleSafeRqBytes = 3u * 1024u * 1024u;
    if (t.prepost_depth > 0 && static_cast<size_t>(t.prepost_depth) * t.slot_bytes > kAppleSafeRqBytes) {
      t.prepost_depth = std::max(1, static_cast<int>(kAppleSafeRqBytes / t.slot_bytes));
    }
    return t;
  }();
  return tuning;
}

IBVWrapper::IBVWrapper() {
  librdma_handle_ = dlopen("librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
  if (librdma_handle_ == nullptr) {
    return;
  }

  LOAD_SYMBOL(ibv_get_device_list, get_device_list);
  LOAD_SYMBOL(ibv_get_device_name, get_device_name);
  LOAD_SYMBOL(ibv_open_device, open_device);
  LOAD_SYMBOL(ibv_free_device_list, free_device_list);
  LOAD_SYMBOL(ibv_close_device, close_device);

  LOAD_SYMBOL(ibv_alloc_pd, alloc_pd);
  LOAD_SYMBOL(ibv_create_qp, create_qp);
  LOAD_SYMBOL(ibv_create_cq, create_cq);
  LOAD_SYMBOL(ibv_destroy_cq, destroy_cq);
  LOAD_SYMBOL(ibv_destroy_qp, destroy_qp);
  LOAD_SYMBOL(ibv_dealloc_pd, dealloc_pd);

  LOAD_SYMBOL(ibv_query_port, query_port);
  LOAD_SYMBOL(ibv_query_gid, query_gid);
  LOAD_SYMBOL(ibv_modify_qp, modify_qp);
  LOAD_SYMBOL(ibv_reg_mr, reg_mr);
  LOAD_SYMBOL(ibv_dereg_mr, dereg_mr);
}

IBVWrapper& ibv() {
  static IBVWrapper wrapper;
  return wrapper;
}

SharedBuffer::SharedBuffer(size_t num_bytes)
    : data_(page_aligned_alloc(num_bytes)), num_bytes_(num_bytes) {}

SharedBuffer::SharedBuffer(SharedBuffer&& b) : data_(nullptr), num_bytes_(0) {
  std::swap(data_, b.data_);
  std::swap(num_bytes_, b.num_bytes_);
  std::swap(memory_regions_, b.memory_regions_);
}

SharedBuffer::~SharedBuffer() {
  for (auto& [pd, mr] : memory_regions_) {
    if (mr) ibv().dereg_mr(mr);
  }
  if (data_ != nullptr) {
    std::free(data_);
  }
}

void SharedBuffer::register_to_protection_domain(ibv_pd* protection_domain) {
  auto [it, inserted] = memory_regions_.insert({protection_domain, nullptr});
  if (!inserted) {
    throw std::runtime_error(
        "[jaccl-fast] Buffer can be registered once per protection domain");
  }
  it->second = ibv().reg_mr(
      protection_domain,
      data_,
      num_bytes_,
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
  if (!it->second) {
    it->second = ibv().reg_mr(
        protection_domain, data_, num_bytes_, IBV_ACCESS_LOCAL_WRITE);
  }
  if (!it->second) {
    throw std::runtime_error("[jaccl-fast] Register memory region failed");
  }
}

FastArena::FastArena(size_t num_bytes)
    : data_(page_aligned_alloc(num_bytes)), num_bytes_(num_bytes) {
  if (num_bytes > 0 && data_ == nullptr) {
    throw std::bad_alloc();
  }
}

FastArena::FastArena(FastArena&& other) noexcept
    : data_(other.data_),
      num_bytes_(other.num_bytes_),
      mrs_(std::move(other.mrs_)) {
  other.data_ = nullptr;
  other.num_bytes_ = 0;
}

FastArena& FastArena::operator=(FastArena&& other) noexcept {
  if (this != &other) {
    release();
    data_ = other.data_;
    num_bytes_ = other.num_bytes_;
    mrs_ = std::move(other.mrs_);
    other.data_ = nullptr;
    other.num_bytes_ = 0;
  }
  return *this;
}

FastArena::~FastArena() {
  release();
}

void FastArena::release() {
  for (ibv_mr* mr : mrs_) {
    if (mr) ibv().dereg_mr(mr);
  }
  mrs_.clear();
  if (data_) {
    std::free(data_);
    data_ = nullptr;
  }
  num_bytes_ = 0;
}

uint32_t FastArena::register_pd(ibv_pd* pd) {
  ibv_mr* mr = ibv().reg_mr(pd, data_, num_bytes_, IBV_ACCESS_LOCAL_WRITE);
  if (!mr) {
    std::ostringstream msg;
    msg << "[jaccl-fast] FastArena ibv_reg_mr(" << num_bytes_
        << " B) failed (errno=" << errno << ")";
    throw std::runtime_error(msg.str());
  }
  mrs_.push_back(mr);
  return mr->lkey;
}

Connection::Connection(ibv_context* ctx_)
    : ctx(ctx_),
      protection_domain(nullptr),
      completion_queue(nullptr),
      queue_pair(nullptr),
      source_gid_index_(0),
      max_inline_data_(0),
      active_mtu_(IBV_MTU_4096) {
  src.local_id = -1;
}

Connection::Connection(Connection&& c) : Connection(nullptr) {
  std::swap(ctx, c.ctx);
  std::swap(protection_domain, c.protection_domain);
  std::swap(completion_queue, c.completion_queue);
  std::swap(queue_pair, c.queue_pair);
  std::swap(src, c.src);
  std::swap(source_gid_index_, c.source_gid_index_);
  std::swap(max_inline_data_, c.max_inline_data_);
  std::swap(active_mtu_, c.active_mtu_);
}

Connection::~Connection() {
  if (queue_pair != nullptr) ibv().destroy_qp(queue_pair);
  if (completion_queue != nullptr) ibv().destroy_cq(completion_queue);
  if (protection_domain != nullptr) ibv().dealloc_pd(protection_domain);
  if (ctx != nullptr) ibv().close_device(ctx);
}

void Connection::allocate_protection_domain() {
  protection_domain = ibv().alloc_pd(ctx);
  if (protection_domain == nullptr) {
    throw std::runtime_error("[jaccl-fast] Couldn't allocate protection domain");
  }
}

void Connection::create_completion_queue(int num_entries) {
  int entries = std::max(num_entries, MAX_SEND_WR + MAX_RECV_WR);
  completion_queue = ibv().create_cq(ctx, entries, nullptr, nullptr, 0);
  if (completion_queue == nullptr) {
    completion_queue = ibv().create_cq(ctx, num_entries, nullptr, nullptr, 0);
  }
  if (completion_queue == nullptr) {
    throw std::runtime_error("[jaccl-fast] Couldn't create completion queue");
  }
}

void Connection::create_queue_pair() {
  const auto& tuning = transport_tuning();
  ibv_qp_init_attr init_attr{};
  init_attr.qp_context = ctx;
  init_attr.send_cq = completion_queue;
  init_attr.recv_cq = completion_queue;
  init_attr.srq = nullptr;
  init_attr.cap.max_send_wr = MAX_SEND_WR;
  init_attr.cap.max_recv_wr = MAX_RECV_WR;
  init_attr.cap.max_send_sge = 1;
  init_attr.cap.max_recv_sge = 1;
  init_attr.cap.max_inline_data = tuning.max_inline_bytes;
  init_attr.qp_type = IBV_QPT_UC;
  init_attr.sq_sig_all = 0;

  queue_pair = ibv().create_qp(protection_domain, &init_attr);
  if (queue_pair == nullptr && tuning.max_inline_bytes > 0) {
    // Fallback without inline if driver rejects requested inline size
    init_attr.cap.max_inline_data = 0;
    queue_pair = ibv().create_qp(protection_domain, &init_attr);
  }
  if (queue_pair == nullptr) {
    int err = errno;
    std::ostringstream msg;
    msg << "[jaccl-fast] Creating queue pair failed: "
        << std::generic_category().message(err) << " (" << err << ")";
    throw std::runtime_error(msg.str());
  }
  max_inline_data_ = std::min(tuning.max_inline_bytes, init_attr.cap.max_inline_data);
}

const Destination& Connection::info() {
  if (queue_pair == nullptr || src.local_id >= 0) {
    return src;
  }

  const auto& tuning = transport_tuning();
  ibv_port_attr port_attr{};
  ibv().query_port(ctx, 1, &port_attr);

  // Auto-select active hardware MTU (IBV_MTU_4096 on M3 Ultra Thunderbolt 5!)
  if (tuning.forced_mtu > 0) {
    active_mtu_ = mtu_from_bytes(tuning.forced_mtu);
  } else if (port_attr.active_mtu >= IBV_MTU_256 && port_attr.active_mtu <= IBV_MTU_4096) {
    active_mtu_ = port_attr.active_mtu;
  } else {
    active_mtu_ = IBV_MTU_1024;
  }

  ibv_gid gid{};
  bool found_gid = false;

  if (tuning.forced_gid_index >= 0 && tuning.forced_gid_index < port_attr.gid_tbl_len) {
    if (ibv().query_gid(ctx, 1, tuning.forced_gid_index, &gid) == 0 &&
        (gid.global.subnet_prefix || gid.global.interface_id)) {
      source_gid_index_ = tuning.forced_gid_index;
      found_gid = true;
    }
  }

  // Prefer link-local IPv6 (fe80::) for zero-config Thunderbolt meshes (thurms-01..06)
  if (!found_gid) {
    for (int i = 0; i < port_attr.gid_tbl_len; i++) {
      ibv_gid tmp{};
      if (ibv().query_gid(ctx, 1, i, &tmp) == 0) {
        if (tmp.raw[0] == 0xfe && (tmp.raw[1] & 0xc0) == 0x80) {
          source_gid_index_ = i;
          gid = tmp;
          found_gid = true;
          break;
        }
      }
    }
  }

  // Fallback to IPv4-mapped GID (::ffff:a.b.c.d) for standard stock JACCL setups
  if (!found_gid) {
    for (int i = 0; i < port_attr.gid_tbl_len; i++) {
      ibv_gid tmp{};
      if (ibv().query_gid(ctx, 1, i, &tmp) == 0) {
        uint64_t prefix = 0;
        uint16_t z = 0, f = 0;
        std::memcpy(&prefix, &tmp.raw[0], 8);
        std::memcpy(&z, &tmp.raw[8], 2);
        std::memcpy(&f, &tmp.raw[10], 2);
        if (prefix == 0 && z == 0 && f == 0xffff) {
          source_gid_index_ = i;
          gid = tmp;
          found_gid = true;
          break;
        }
      }
    }
  }

  if (!found_gid) {
    throw std::runtime_error(
        "[jaccl-fast] No link-local IPv6 or IPv4-mapped GID found on RDMA port");
  }

  src.local_id = port_attr.lid;
  src.queue_pair_number = static_cast<int>(queue_pair->qp_num);
  src.packet_sequence_number = 7;
  src.global_identifier = gid;
  return src;
}

void Connection::queue_pair_init() {
  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_INIT;
  attr.port_num = 1;
  attr.pkey_index = 0;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE;

  int mask =
      IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;

  int status = ibv().modify_qp(queue_pair, &attr, mask);
  if (status != 0) {
    // Fallback to full access flags if a driver build expects them
    attr.qp_access_flags =
        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    status = ibv().modify_qp(queue_pair, &attr, mask);
  }
  if (status != 0) {
    std::ostringstream msg;
    msg << "[jaccl-fast] Changing queue pair to INIT failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

void Connection::queue_pair_rtr(const Destination& dst) {
  // Ensure active_mtu_ & source_gid_index_ are populated even if caller didn't call info()
  if (src.local_id < 0) {
    info();
  }

  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = active_mtu_;
  attr.rq_psn = static_cast<uint32_t>(dst.packet_sequence_number);
  attr.dest_qp_num = static_cast<uint32_t>(dst.queue_pair_number);
  attr.ah_attr.dlid = static_cast<uint16_t>(dst.local_id);
  attr.ah_attr.sl = 0;
  attr.ah_attr.src_path_bits = 0;
  attr.ah_attr.port_num = 1;
  attr.ah_attr.is_global = 0;

  if (dst.global_identifier.global.interface_id ||
      dst.global_identifier.global.subnet_prefix) {
    attr.ah_attr.is_global = 1;
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.grh.dgid = dst.global_identifier;
    attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(source_gid_index_);
  }

  int mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
      IBV_QP_RQ_PSN;

  int status = ibv().modify_qp(queue_pair, &attr, mask);
  if (status != 0 && attr.path_mtu != IBV_MTU_1024) {
    // Graceful fallback to IBV_MTU_1024 if driver rejects 4096/2048
    attr.path_mtu = IBV_MTU_1024;
    active_mtu_ = IBV_MTU_1024;
    status = ibv().modify_qp(queue_pair, &attr, mask);
  }
  if (status != 0) {
    std::ostringstream msg;
    msg << "[jaccl-fast] Changing queue pair to RTR failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

void Connection::queue_pair_rts() {
  ibv_qp_attr attr{};
  attr.qp_state = IBV_QPS_RTS;
  attr.sq_psn = static_cast<uint32_t>(src.packet_sequence_number);

  int mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
  if (int status = ibv().modify_qp(queue_pair, &attr, mask); status != 0) {
    std::ostringstream msg;
    msg << "[jaccl-fast] Changing queue pair to RTS failed with errno " << status;
    throw std::invalid_argument(msg.str());
  }
}

std::vector<Connection> create_connections(
    const std::vector<std::string>& device_names) {
  std::vector<Connection> connections;
  connections.reserve(device_names.size());
  int num_devices = 0;
  ibv_device** devices = ibv().get_device_list(&num_devices);
  for (auto& name : device_names) {
    if (name.empty()) {
      connections.emplace_back(nullptr);
      continue;
    }
    bool found = false;
    for (int i = 0; i < num_devices; i++) {
      if (name == ibv().get_device_name(devices[i])) {
        auto ctx = ibv().open_device(devices[i]);
        if (ctx == nullptr) {
          ibv().free_device_list(devices);
          std::ostringstream msg;
          msg << "[jaccl-fast] Could not open device " << name;
          throw std::runtime_error(msg.str());
        }
        connections.emplace_back(ctx);
        found = true;
        break;
      }
    }
    if (!found) {
      ibv().free_device_list(devices);
      std::ostringstream msg;
      msg << "[jaccl-fast] Could not find device " << name << " ("
          << num_devices << " available)";
      throw std::runtime_error(msg.str());
    }
  }
  ibv().free_device_list(devices);
  return connections;
}

TCPAllGather::TCPAllGather(int rank, int size, const char* addr)
    : rank_(rank), size_(size) {
  auto address = parse_address(addr);
  if (rank_ == 0) {
    TCPSocket server(IBV_TAG);
    server.listen(IBV_TAG, address);
    for (int i = 0; i < size - 1; i++) {
      sockets_.push_back(server.accept(IBV_TAG));
    }
    std::vector<int> ranks(size - 1);
    for (int i = 0; i < size - 1; i++) {
      sockets_[i].recv(IBV_TAG, reinterpret_cast<char*>(&ranks[i]), sizeof(int));
      ranks[i]--;
    }
    for (int i = 0; i < size - 1; i++) {
      while (i != ranks[i]) {
        std::swap(sockets_[i], sockets_[ranks[i]]);
        std::swap(ranks[i], ranks[ranks[i]]);
      }
    }
  } else {
    sockets_.push_back(
        TCPSocket::connect(
            IBV_TAG, address, 4, 1000, [](int attempt, int wait) {
              std::cerr << IBV_TAG << " Connection attempt " << attempt
                        << " waiting " << wait << " ms" << std::endl;
            }));
    sockets_[0].send(IBV_TAG, reinterpret_cast<char*>(&rank_), sizeof(int));
  }
}

void TCPAllGather::operator()(const char* src, char* dst, size_t n_bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (rank_ == 0) {
    std::memcpy(dst, src, n_bytes);
    for (int i = 1; i < size_; i++) {
      sockets_[i - 1].recv(IBV_TAG, dst + i * n_bytes, n_bytes);
    }
    for (int i = 1; i < size_; i++) {
      sockets_[i - 1].send(IBV_TAG, dst, size_ * n_bytes);
    }
  } else {
    sockets_[0].send(IBV_TAG, src, n_bytes);
    sockets_[0].recv(IBV_TAG, dst, size_ * n_bytes);
  }
}

SideChannel::SideChannel(int rank, int size, AllGatherFn agf)
    : rank_(rank), size_(size), all_gather_fn_(std::move(agf)) {}

SideChannel::SideChannel(SideChannel&& sc)
    : rank_(sc.rank_),
      size_(sc.size_),
      all_gather_fn_(std::move(sc.all_gather_fn_)) {
  sc.rank_ = -1;
  sc.size_ = -1;
}

} // namespace jaccl
