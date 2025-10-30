/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch processing utility functions.
 * Provides common operations for directory scanning, image loading,
 * label extraction, rotation augmentation, feature extraction, and
 * directory management.
 */

 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 #include <sys/stat.h>
 
 int createDirectoryIfNotExists(const std::string &path) {
   struct stat info;
   
   // Check if directory already exists
   if (stat(path.c_str(), &info) == 0) {
     if (info.st_mode & S_IFDIR) {
       return 0;  // Directory exists
     } else {
       std::cerr << "Error: Path exists but is not a directory: " << path << std::endl;
       return -1;
     }
   }
   
   // Create directory with read/write/execute permissions
   if (mkdir(path.c_str(), 0755) != 0) {
     std::cerr << "Error: Could not create directory: " << path << std::endl;
     return -1;
   }
   
   std::cout << "Created directory: " << path << std::endl;
   return 0;
 }
 
 std::string extractLabelFromFilename(const std::string &filename) {
   std::string name = filename;
   
   // Remove file extension
   size_t dot_pos = name.find_last_of('.');
   if (dot_pos != std::string::npos) {
     name = name.substr(0, dot_pos);
   }
   
   // Remove trailing digits
   size_t i = name.length();
   while (i > 0 && std::isdigit(name[i - 1])) {
     i--;
   }
   
   return name.substr(0, i);
 }
 
 int rotateImage90Increments(const cv::Mat &src, cv::Mat &dst, int num_rotations) {
   // Normalize rotation count to 0-3 range
   num_rotations = num_rotations % 4;
   
   // Apply appropriate rotation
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
   
   // Open directory for scanning
   DIR *dir = opendir(directory_path.c_str());
   if (!dir) {
     std::cerr << "Error: Cannot open directory: " << directory_path << std::endl;
     return -1;
   }
   
   struct dirent *entry;
   
   // Scan all directory entries
   while ((entry = readdir(dir)) != nullptr) {
     std::string filename = entry->d_name;
     
     // Skip current and parent directory entries
     if (filename == "." || filename == "..") continue;
     
     // Extract and validate file extension
     std::string extension = "";
     size_t dot_pos = filename.find_last_of('.');
     if (dot_pos != std::string::npos) {
       extension = filename.substr(dot_pos);
       std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
     }
     
     // Filter for image file extensions
     if (extension != ".png" && extension != ".jpg" && 
         extension != ".jpeg" && extension != ".bmp") {
       continue;
     }
     
     // Load image file
     std::string filepath = directory_path + "/" + filename;
     cv::Mat image = cv::imread(filepath);
     
     if (image.empty()) {
       std::cerr << "Warning: Could not load image: " << filepath << std::endl;
       continue;
     }
     
     // Create BatchImage structure
     BatchImage bi;
     bi.filepath = filepath;
     bi.filename = filename;
     bi.label = extractLabelFromFilename(filename);
     bi.image = image;
     
     images.push_back(bi);
   }
   
   closedir(dir);
   
   // Sort images alphabetically by filename for consistent ordering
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
   
   // Step 1: Apply thresholding pipeline
   cv::Mat thresholded;
   thresholdPipeline(image, thresholded, use_saturation, -1);
   
   // Step 2: Morphological cleanup to remove noise and fill holes
   cv::Mat cleaned;
   morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
   
   // Step 3: Connected components analysis
   cv::Mat labels, stats, centroids;
   connectedComponents(cleaned, labels, stats, centroids);
   
   // Step 4: Filter regions by minimum area
   int total_pixels = image.rows * image.cols;
   int min_region_area = static_cast<int>(total_pixels * min_area_percent / 100.0);
   
   std::vector<int> valid_labels;
   filterRegionsByArea(labels, stats, min_region_area, valid_labels);
   
   // Verify at least one valid region found
   if (valid_labels.empty()) {
     return -1;
   }
   
   // Step 5: Extract detailed region statistics
   std::vector<RegionStats> region_stats;
   extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
   
   // Step 6: Sort regions by area (largest first)
   std::sort(region_stats.begin(), region_stats.end(),
             [](const RegionStats &a, const RegionStats &b) {
               return a.area > b.area;
             });
   
   // Step 7: Extract features from largest region
   RegionStats largest = region_stats[0];
   
   extractFeatures(labels, largest.label, largest.bbox, 
                  largest.centroid, largest.area, features);
   
   return 0;
 }