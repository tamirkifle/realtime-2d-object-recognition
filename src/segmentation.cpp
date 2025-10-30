/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of connected components analysis and region
 * segmentation. Provides region identification, filtering, statistics
 * extraction, and color visualization with temporal consistency.
 */

 #include "segmentation.h"
 #include <algorithm>
 #include <random>
 
 int connectedComponents(cv::Mat &src, cv::Mat &labels, cv::Mat &stats, 
                         cv::Mat &centroids) {
   // Use OpenCV's optimized connected components with 8-connectivity
   int num_labels = cv::connectedComponentsWithStats(src, labels, stats, 
                                                      centroids, 8, CV_32S);
   return num_labels;
 }
 
 int filterRegionsByArea(cv::Mat &labels, cv::Mat &stats, int min_area,
                         std::vector<int> &valid_labels) {
   valid_labels.clear();
   
   int num_labels = stats.rows;
   
   // Filter regions excluding background (label 0)
   for (int i = 1; i < num_labels; i++) {
     int area = stats.at<int>(i, cv::CC_STAT_AREA);
     if (area >= min_area) {
       valid_labels.push_back(i);
     }
   }
   
   return valid_labels.size();
 }
 
 int extractRegionStats(cv::Mat &labels, cv::Mat &stats, cv::Mat &centroids,
                        std::vector<int> &valid_labels,
                        std::vector<RegionStats> &region_stats) {
   region_stats.clear();
   
   // Convert OpenCV stats to convenient structures
   for (int label : valid_labels) {
     RegionStats rs;
     rs.label = label;
     rs.area = stats.at<int>(label, cv::CC_STAT_AREA);
     rs.centroid.x = static_cast<int>(centroids.at<double>(label, 0));
     rs.centroid.y = static_cast<int>(centroids.at<double>(label, 1));
     
     // Extract bounding box
     int x = stats.at<int>(label, cv::CC_STAT_LEFT);
     int y = stats.at<int>(label, cv::CC_STAT_TOP);
     int w = stats.at<int>(label, cv::CC_STAT_WIDTH);
     int h = stats.at<int>(label, cv::CC_STAT_HEIGHT);
     rs.bbox = cv::Rect(x, y, w, h);
     
     rs.touches_border = touchesBorder(rs.bbox, labels.size());
     
     region_stats.push_back(rs);
   }
   
   return 0;
 }
 
 bool touchesBorder(const cv::Rect &bbox, cv::Size image_size) {
   // Check if bounding box touches any image edge
   return (bbox.x == 0 || bbox.y == 0 || 
           bbox.x + bbox.width >= image_size.width ||
           bbox.y + bbox.height >= image_size.height);
 }
 
 int createColoredRegionMap(cv::Mat &labels, std::vector<int> &valid_labels,
                            cv::Mat &dst, std::vector<RegionStats> *region_stats,
                            std::map<int, std::pair<cv::Point, cv::Vec3b>> *color_memory) {
   dst = cv::Mat::zeros(labels.size(), CV_8UC3);
   
   std::map<int, cv::Vec3b> label_to_color;
   
   // Use temporal consistency if region stats and color memory provided
   if (region_stats != nullptr && color_memory != nullptr) {
     std::map<int, std::pair<cv::Point, cv::Vec3b>> new_memory;
     
     // Match regions to previous frame by centroid proximity
     for (size_t i = 0; i < region_stats->size(); i++) {
       const RegionStats &rs = (*region_stats)[i];
       cv::Vec3b assigned_color;
       bool color_found = false;
       
       double min_distance = 50.0;  // Maximum tracking distance
       for (auto &prev : *color_memory) {
         cv::Point prev_centroid = prev.second.first;
         double dx = rs.centroid.x - prev_centroid.x;
         double dy = rs.centroid.y - prev_centroid.y;
         double distance = std::sqrt(dx * dx + dy * dy);
         
         // If close enough, reuse previous color
         if (distance < min_distance) {
           assigned_color = prev.second.second;
           color_found = true;
           min_distance = distance;
         }
       }
       
       // Generate new random color if no match
       if (!color_found) {
         std::random_device rd;
         std::mt19937 gen(rd());
         std::uniform_int_distribution<> dis(50, 255);
         assigned_color = cv::Vec3b(dis(gen), dis(gen), dis(gen));
       }
       
       label_to_color[rs.label] = assigned_color;
       new_memory[rs.label] = std::make_pair(rs.centroid, assigned_color);
     }
     
     *color_memory = new_memory;
     
   } else {
     // No temporal consistency: assign random colors
     std::random_device rd;
     std::mt19937 gen(rd());
     std::uniform_int_distribution<> dis(50, 255);
     
     for (int label : valid_labels) {
       cv::Vec3b color(dis(gen), dis(gen), dis(gen));
       label_to_color[label] = color;
     }
   }
   
   // Color each pixel according to its label
   for (int i = 0; i < labels.rows; i++) {
     int *label_row = labels.ptr<int>(i);
     cv::Vec3b *dst_row = dst.ptr<cv::Vec3b>(i);
     
     for (int j = 0; j < labels.cols; j++) {
       int label = label_row[j];
       if (label > 0 && label_to_color.find(label) != label_to_color.end()) {
         dst_row[j] = label_to_color[label];
       }
     }
   }
   
   return 0;
 }
 
 int findLargestRegions(std::vector<RegionStats> &region_stats, int N,
                        std::vector<RegionStats> &largest_regions) {
   largest_regions.clear();
   
   // Sort by area in descending order
   std::vector<RegionStats> sorted_regions = region_stats;
   std::sort(sorted_regions.begin(), sorted_regions.end(),
             [](const RegionStats &a, const RegionStats &b) {
               return a.area > b.area;
             });
   
   // Return top N regions
   int count = std::min(N, static_cast<int>(sorted_regions.size()));
   for (int i = 0; i < count; i++) {
     largest_regions.push_back(sorted_regions[i]);
   }
   
   return 0;
 }
 
 int findCentralRegion(std::vector<RegionStats> &region_stats, 
                       cv::Size image_size, RegionStats &central_region) {
   cv::Point image_center(image_size.width / 2, image_size.height / 2);
   
   double min_distance = std::numeric_limits<double>::max();
   bool found = false;
   
   // Find non-border region closest to image center
   for (const auto &rs : region_stats) {
     if (rs.touches_border) {
       continue;
     }
     
     double dx = rs.centroid.x - image_center.x;
     double dy = rs.centroid.y - image_center.y;
     double distance = std::sqrt(dx * dx + dy * dy);
     
     if (distance < min_distance) {
       min_distance = distance;
       central_region = rs;
       found = true;
     }
   }
   
   return found ? 0 : -1;
 }
 
 int drawRegionInfo(cv::Mat &src, std::vector<RegionStats> &region_stats,
                    bool draw_bbox, bool draw_centroid, bool draw_label) {
   for (const auto &rs : region_stats) {
     // Draw bounding box
     if (draw_bbox) {
       cv::rectangle(src, rs.bbox, cv::Scalar(0, 255, 0), 2);
     }
     
     // Draw centroid marker
     if (draw_centroid) {
       cv::circle(src, rs.centroid, 5, cv::Scalar(0, 0, 255), -1);
       cv::circle(src, rs.centroid, 6, cv::Scalar(255, 255, 255), 1);
     }
     
     // Draw label text
     if (draw_label) {
       std::string label_text = "Area: " + std::to_string(rs.area);
       cv::putText(src, label_text, 
                   cv::Point(rs.bbox.x, rs.bbox.y - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                   cv::Scalar(255, 255, 0), 1);
     }
   }
   
   return 0;
 }