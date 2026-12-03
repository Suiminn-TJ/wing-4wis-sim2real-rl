#include <gazebo/gazebo.hh>
#include <gazebo/physics/World.hh>
#include <gazebo/sensors/ImuSensor.hh>
#include <gazebo/sensors/RaySensor.hh>
#include <gazebo/sensors/SensorManager.hh>
#include <gazebo/msgs/link_data.pb.h>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <chrono>
#include <dlfcn.h>
using namespace gazebo;
namespace {
std::mutex delivery_mutex;
std::condition_variable delivered;
const void* imu_identity{};
long long data_ns=-1;
void observe_link_data(const void* target,const void* address){
  const auto& msg=*static_cast<const boost::shared_ptr<const msgs::LinkData>*>(address);
  std::lock_guard<std::mutex> lock(delivery_mutex);
  if(target==imu_identity){data_ns=static_cast<long long>(msg->time().sec())*1000000000+msg->time().nsec();delivered.notify_all();}
}
long long ns(common::Time t){return static_cast<long long>(t.sec)*1000000000+t.nsec;}
}
class SingleClock final: public WorldPlugin {
 sensors::ImuSensorPtr imu;
 sensors::SensorPtr ray;
 event::ConnectionPtr update;
 std::ofstream log;
 long long phase=0; std::string phase_file; bool epoch_defined=false;
 bool discovered=false;
 using Register=void(*)(void(*)(const void*,const void*)); Register reg=nullptr;
 void tick(const common::UpdateInfo &info){
   const auto t=ns(info.simTime);
   if(!discovered){
     for(const auto& s:sensors::SensorManager::Instance()->GetSensors()){
       if(s->Name()=="chassis_lidar")ray=s;
       if(s->Name()=="chassis_imu"){
         imu=std::dynamic_pointer_cast<sensors::ImuSensor>(s);
         std::lock_guard<std::mutex> lock(delivery_mutex);imu_identity=imu.get();
       }
     }
     if(!imu||!ray)return;
     discovered=true;
   }
   if(!epoch_defined&&!phase_file.empty()){
     std::ifstream config(phase_file); long long v;
     if(config>>v){phase=v;epoch_defined=true;log<<"phase,"<<t<<","<<phase<<std::endl;}
   }
   if((t-phase+100000000)%5000000==1000000){
     long long observed;
     {std::unique_lock<std::mutex> lock(delivery_mutex);
      if(data_ns<0){log<<"warm,"<<t<<","<<data_ns<<std::endl;return;}
      delivered.wait_for(lock,std::chrono::milliseconds(200),[&](){return data_ns>=t-1000000;});
      observed=data_ns;}
     if(observed==t-1000000)imu->Update(true);
     log<<"imu,"<<t<<","<<observed<<","<<ns(imu->LastMeasurementTime())<<","<<ns(imu->LastUpdateTime())<<std::endl;
   }
   if((t-phase+100000000)%100000000==8000000){
     ray->Update(true);
     log<<"ray,"<<t<<","<<ns(ray->LastMeasurementTime())<<","<<ns(ray->LastUpdateTime())<<std::endl;
   }
 }
 public:
 void Load(physics::WorldPtr,sdf::ElementPtr conf)override{
   reg=(Register)dlsym(RTLD_DEFAULT,"wing_clock_listener");if(!reg)gzthrow("missing single clock installation");
   log.open(conf->Get<std::string>("file"));
   if(conf->HasElement("phase_file"))phase_file=conf->Get<std::string>("phase_file");
   reg(&observe_link_data);
   update=event::Events::ConnectWorldUpdateBegin([this](const common::UpdateInfo& i){tick(i);});
 }
 ~SingleClock()override{if(reg)reg(nullptr);update.reset();}
};
GZ_REGISTER_WORLD_PLUGIN(SingleClock)
