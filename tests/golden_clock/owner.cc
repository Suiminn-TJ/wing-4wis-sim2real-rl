#include <atomic>
#include <cstdlib>
#include <dlfcn.h>
using Seen = void (*)(const void*,const void*);
static std::atomic<Seen> note{nullptr};
extern "C" void wing_clock_listener(Seen fn){ note.store(fn); }
extern "C" void no_sensor_workers(void* self) asm("_ZN6gazebo7sensors13SensorManager10RunThreadsEv");
extern "C" void no_sensor_workers(void* self){
  if(std::getenv("WING_GOLDEN_SINGLE_CLOCK"))return;
  using Fn=void(*)(void*);static auto original=(Fn)dlsym(RTLD_NEXT,"_ZN6gazebo7sensors13SensorManager10RunThreadsEv"); original(self);
}
extern "C" void imu_input(void*,const void*) asm("_ZN6gazebo7sensors9ImuSensor10OnLinkDataERKN5boost10shared_ptrIKNS_4msgs8LinkDataEEE");
extern "C" void imu_input(void* self,const void* message){
  using Fn=void(*)(void*,const void*);static auto original=(Fn)dlsym(RTLD_NEXT,"_ZN6gazebo7sensors9ImuSensor10OnLinkDataERKN5boost10shared_ptrIKNS_4msgs8LinkDataEEE");
  original(self,message);
  if(auto fn=note.load())fn(self,message);
}
