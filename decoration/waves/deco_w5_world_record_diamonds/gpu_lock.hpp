#pragma once
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <stdexcept>
// Serialize complete shards. CUDA context time-slicing stalls short lattice launches.
struct GpuLock {
    int fd=open(".build/gpu.lock",O_RDWR|O_CREAT,0600);
    GpuLock(){if(fd<0 || flock(fd,LOCK_EX))throw std::runtime_error("GPU shard lock");}
    ~GpuLock(){close(fd);}
};
