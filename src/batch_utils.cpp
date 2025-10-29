/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch processing utility functions.
 */

 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 
 std::string extractLabelFromFilename(const std::string &filename) {
   std::string name = filename;
   
   size_t dot_pos = name.find_last_of('.');
   if (dot_pos != std::string::npos) {
     name = name.substr(0, dot_pos);
   }
   
   size_t i = name.length();
   while (i > 0 && std::isdigit(name[i - 1])) {
     i--;
   }
   
   return name.substr(0, i);
 }
 
 int rotateImage90Increments(const cv::Mat &src, cv::Mat &dst, int num_rotations) {
   num_rotations = num_rotations % 4;
   
   if (num_rotations == 0) {
     dst = src.clone();
   } else if (num_rotations == 1) {
     cv::rotate(src, dst, cv::ROTATE_90_CLOCKWISE);
   } else if (num_rotations == 2) {
     cv::rotate(src, dst, cv::ROTATE_180);
   } else if (num_rotations == 3) {
     cv::rotate(src, dst, cv::ROTATE_90_COUNTERCLOCKWISE);
   }
   
   return 0;
 }
 
 int loadImagesFromDirectory(const std::string &directory_path,
                             std::vector<BatchImage> &images) {
   images.clear();
   
   DIR *dir = opendir(directory_path.c_str());
   if (!dir) {
     std::cerr << "Error: Cannot open directory: " << directory_path << std::endl;
     return -1;
   }
   
   struct dirent *entry;
   while ((entry = readdir(dir)) != nullptr) {
     std::string filename = entry->d_name;
     
     if (filename == "." || filename == "..") continue;
     
     std::string extension = "";
     size_t dot_pos = filename.find_last_of('.');
     if (dot_pos != std::string::npos) {
       extension = filename.substr(dot_pos);
       std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
     }
     
     if (extension != ".png" && extension != ".jpg" && 
         extension != ".jpeg" && extension != ".bmp") {
       continue;
     }
     
     std::string filepath = directory_path + "/" + filename;
     cv::Mat image = cv::imread(filepath);
     
     if (image.empty()) {
       std::cerr << "Warning: Could not load image: " << filepath << std::endl;
       continue;
     }
     
     BatchImage bi;
     bi.filepath = filepath;
     bi.filename = filename;
     bi.label = extractLabelFromFilename(filename);
     bi.image = image;
     
     images.push_back(bi);
   }
   
   closedir(dir);
   
   std::sort(images.begin(), images.end(),
             [](const BatchImage &a, const BatchImage &b) {
               return a.filename < b.filename;
             });
   
   return images.size();
 }
 
 int processImageForFeatures(cv::Mat &image, FeatureVector &features,
                             bool use_saturation,
                             int morph_close_size,
                             int morph_open_size,
                             float min_area_percent) {
   cv::Mat thresholded;
   thresholdPipeline(image, thresholded, use_saturation, -1);
   
   cv::Mat cleaned;
   morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
   
   cv::Mat labels, stats, centroids;
   connectedComponents(cleaned, labels, stats, centroids);
   
   int total_pixels = image.rows * image.cols;
   int min_region_area = static_cast<int>(total_pixels * min_area_percent / 100.0);
   
   std::vector<int> valid_labels;
   filterRegionsByArea(labels, stats, min_region_area, valid_labels);
   
   if (valid_labels.empty()) {
     return -1;
   }
   
   std::vector<RegionStats> region_stats;
   extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
   
   std::sort(region_stats.begin(), region_stats.end(),
             [](const RegionStats &a, const RegionStats &b) {
               return a.area > b.area;
             });
   
   RegionStats largest = region_stats[0];
   
   extractFeatures(labels, largest.label, largest.bbox, 
                  largest.centroid, largest.area, features);
   
   return 0;
 }