/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch processing utility functions.
 * Provides common operations for directory scanning, image loading,
 * label extraction, rotation augmentation, feature extraction, and
 *64x64 training image preparation for eigenspace.
 */

 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "eigenspace.h"
 #include <iostream>
 #include <dirent.h>
 #include <algorithm>
 #include <sys/stat.h>
 #include <sstream>
 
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
 
 int prepareTrainingImages(cv::Mat &image,
                          const std::string &label,
                          const std::string &output_dir,
                          const std::string &filename_prefix,
                          bool use_saturation,
                          int morph_close_size,
                          int morph_open_size,
                          float min_area_percent) {
   
   // Threshold image to separate object from background
   cv::Mat thresholded;
   thresholdPipeline(image, thresholded, use_saturation, -1);
   
   // Clean up binary image with morphological operations
   cv::Mat cleaned;
   morphCleanup(thresholded, cleaned, morph_close_size, morph_open_size);
   
   // Segment image into regions
   cv::Mat labels, stats, centroids;
   connectedComponents(cleaned, labels, stats, centroids);
   
   // Filter regions by minimum area
   int total_pixels = image.rows * image.cols;
   int min_region_area = static_cast<int>(total_pixels * min_area_percent / 100.0);
   
   std::vector<int> valid_labels;
   filterRegionsByArea(labels, stats, min_region_area, valid_labels);
   
   if (valid_labels.empty()) {
     std::cerr << "  Warning: No valid regions found" << std::endl;
     return -1;
   }
   
   // Extract statistics for valid regions
   std::vector<RegionStats> region_stats;
   extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
   
   // Sort by area to get largest region
   std::sort(region_stats.begin(), region_stats.end(),
             [](const RegionStats &a, const RegionStats &b) {
               return a.area > b.area;
             });
   
   RegionStats largest = region_stats[0];
   
   // Compute orientation using central moments
   cv::Moments moments = computeCentralMoments(labels, largest.label);
   double angle = computeOrientationAngle(moments);
   cv::RotatedRect obb = computeOrientedBoundingBox(labels, largest.label,
                                                     largest.centroid, angle);
   
   // Compute projection extents from OBB for consistent cropping
   float minE1, maxE1, minE2, maxE2;
   computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
   
   std::cout << "  Angle: " << (angle * 180.0 / M_PI) << " deg"
             << ", OBB: " << obb.size.width << "x" << obb.size.height << std::endl;
   
   // Create clean image with background removed
   cv::Mat clean_image;
   createBackgroundRemovedImage(image, labels, largest.label, clean_image);
   
   // Prepare embedding image (rotated and cropped)
   cv::Mat embimage;
   prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                     largest.centroid.y, angle,
                     minE1, maxE1, minE2, maxE2, 0);
   
   // Generate 4 rotated 64x64 versions ready for eigenspace PCA
   for (int rotation = 0; rotation < 4; rotation++) {
     cv::Mat rotated_embimage;
     rotateImage90Increments(embimage, rotated_embimage, rotation);
     
     // Prepare for eigenspace (resize to 64x64)
     cv::Mat image_vector;
     prepareForEigenspace(rotated_embimage, image_vector);
     cv::Mat final_64x64 = image_vector.reshape(1, 64);
     final_64x64.convertTo(final_64x64, CV_8U);
     
     // Save 64x64 prepared image as primary training file
     std::ostringstream train_filename;
     train_filename << output_dir << "/" << filename_prefix 
                    << "_r" << (rotation * 90) << ".jpg";
     
     cv::imwrite(train_filename.str(), final_64x64);
     std::cout << "  Rotation " << (rotation * 90) << "°: Saved 64x64 " 
               << train_filename.str() << std::endl;
   }
   
   return 0;
 }