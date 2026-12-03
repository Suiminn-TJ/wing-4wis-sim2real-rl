#include <gazebo/gazebo.hh>
#include <gazebo/physics/World.hh>
#include <gazebo/sensors/ImuSensor.hh>
#include <gazebo/sensors/SensorManager.hh>
#include <fstream>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
class ImuStamp final : public gazebo::WorldPlugin {
  gazebo::sensors::ImuSensorPtr imu;
  gazebo::event::ConnectionPtr search, updates;
  std::ofstream file;
  static int64_t ns(const gazebo::common::Time &t) {return int64_t(t.sec)*1000000000+t.nsec;}
  void capture(){
    const auto msg=imu->ImuMessage();
    const auto &t=msg.stamp();
    const auto q=imu->Orientation();
    const auto w=imu->AngularVelocity();
    const auto a=imu->LinearAcceleration();
    const int64_t times[]={ns(imu->LastUpdateTime()),ns(imu->LastMeasurementTime()),int64_t(t.sec())*1000000000+t.nsec()};
    const double v[]={q.X(),q.Y(),q.Z(),q.W(),w.X(),w.Y(),w.Z(),a.X(),a.Y(),a.Z()};
    file.write(reinterpret_cast<const char*>(times),sizeof times);
    file.write(reinterpret_cast<const char*>(v),sizeof v);
    file.flush();
  }
  void attach(){
    if(imu)return;
    for(const auto& s:gazebo::sensors::SensorManager::Instance()->GetSensors()){
      if(s->Name()!="chassis_imu")continue;
      imu=std::dynamic_pointer_cast<gazebo::sensors::ImuSensor>(s);
      if(!imu)throw std::runtime_error("registered source is not an IMU");
      updates=imu->ConnectUpdated([this](){capture();});
      break;
    }
  }
 public:
  void Load(gazebo::physics::WorldPtr,sdf::ElementPtr sdf)override{
    file.open(sdf->Get<std::string>("file"),std::ios::out|std::ios::binary);
    if(!file)throw std::runtime_error("cannot record source clock");
    search=gazebo::event::Events::ConnectWorldUpdateBegin([this](const gazebo::common::UpdateInfo&){attach();});
  }
  ~ImuStamp()override{search.reset();updates.reset();}
};
GZ_REGISTER_WORLD_PLUGIN(ImuStamp)
