#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/io/pcd_io.h>

#include <vtkSmartPointer.h>
#include <vtkSTLReader.h>
#include <vtkPolyData.h>
#include <vtkPoints.h>
#include <vtkPolyDataPointSampler.h>

int main(int argc, char** argv)
{
    ros::init(argc, argv, "stl_sampling_vtk_node");
    ros::NodeHandle nh("~");

    // === 参数读取 ===
    std::string stl_file, output_pcd;
    double sample_distance;
    nh.param<std::string>("stl_file", stl_file, "/home/shenlu/code/airplane_ws/src/airplane_formation_control/worlds/c919_single.stl");
    nh.param<std::string>("output_pcd", output_pcd, "/home/shenlu/code/airplane_ws/src/airplane_formation_control/pointcloud/c919_single.pcd");
    nh.param<double>("sample_distance", sample_distance, 0.001);  // 点之间的最小距离（越小越密集）

    // === 读取 STL ===
    vtkSmartPointer<vtkSTLReader> reader = vtkSmartPointer<vtkSTLReader>::New();
    reader->SetFileName(stl_file.c_str());
    reader->Update();

    vtkSmartPointer<vtkPolyData> polydata = reader->GetOutput();
    if (!polydata || polydata->GetNumberOfPoints() == 0)
    {
        return -1;
    }

    // === 使用 VTK 进行均匀表面采样 ===
    vtkSmartPointer<vtkPolyDataPointSampler> sampler = vtkSmartPointer<vtkPolyDataPointSampler>::New();
    sampler->SetInputData(polydata);
    sampler->SetDistance(sample_distance);  // 控制点云密度
    sampler->Update();

    vtkSmartPointer<vtkPolyData> sampled_poly = sampler->GetOutput();
    vtkSmartPointer<vtkPoints> points = sampled_poly->GetPoints();

    // === 转为 PCL 点云 ===
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i)
    {
        double p[3];
        points->GetPoint(i, p);
        // cloud->points.emplace_back(p[0], p[1], p[2]);
        cloud->points.emplace_back(p[0] * 50 - 50, p[1] * 50 - 100, p[2] * 50 + 0.1);
    }
    cloud->width = cloud->points.size();
    cloud->height = 1;
    cloud->is_dense = true;


    // === 保存为 .pcd 文件 ===
    pcl::io::savePCDFileBinary(output_pcd, *cloud);


    // === 发布为 ROS 点云消息 ===
    ros::Publisher cloud_pub = nh.advertise<sensor_msgs::PointCloud2>("/robot1/map", 1, true);
    sensor_msgs::PointCloud2 cloud_msg;
    pcl::toROSMsg(*cloud, cloud_msg);
    cloud_msg.header.frame_id = "world";
    cloud_msg.header.stamp = ros::Time::now();
    cloud_pub.publish(cloud_msg);



    ros::spin();

    return 0;
}
