/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of eigenspace-based classification using PCA.
 * Provides functions to build eigenspace from training images, project
 * images into reduced dimensional space, and classify using nearest-neighbor
 * in embedding space. Enables one-shot learning with minimal samples.
 */

 #include "eigenspace.h"
 #include <iostream>
 #include <fstream>
 #include <cmath>
 #include <limits>
 
 /**
 * Canonicalizes orientation by ensuring consistent vertical alignment.
 * Computes center of mass along secondary axis and flips if needed.
 * 
 * @param image Input image (rotated so primary axis is horizontal)
 * @param labels Label map (rotated)
 * @param region_label Region to analyze
 * @return true if image should be flipped vertically
 */
bool shouldFlipVertically(cv::Mat &image, cv::Mat &labels, int region_label) {
  double sum_y = 0.0;
  int count = 0;
  
  int center_y = labels.rows / 2;
  
  // Compute weighted centroid along Y-axis for the region
  for (int i = 0; i < labels.rows; i++) {
    int *label_row = labels.ptr<int>(i);
    for (int j = 0; j < labels.cols; j++) {
      if (label_row[j] == region_label) {
        sum_y += (i - center_y);  // Relative to image center
        count++;
      }
    }
  }
  
  if (count == 0) return false;
  
  double avg_y = sum_y / count;
  
  // If center of mass is above center (negative Y), flip to make it below
  return avg_y < 0;
}

 int createBackgroundRemovedImage(cv::Mat &src, cv::Mat &labels, int region_label,
                                  cv::Mat &dst) {
   // Create white background image
   dst = cv::Mat(src.size(), src.type(), cv::Scalar(255, 255, 255));
   
   // Copy only pixels belonging to target region
   for (int i = 0; i < src.rows; i++) {
     int *label_row = labels.ptr<int>(i);
     for (int j = 0; j < src.cols; j++) {
       if (label_row[j] == region_label) {
         if (src.channels() == 3) {
           dst.at<cv::Vec3b>(i, j) = src.at<cv::Vec3b>(i, j);
         } else {
           dst.at<uchar>(i, j) = src.at<uchar>(i, j);
         }
       }
     }
   }
   
   return 0;
 }
 
 int computeExtentsFromOBB(const cv::RotatedRect &obb,
                           float &minE1, float &maxE1,
                           float &minE2, float &maxE2,
                           float padding) {
   // Calculate extents from OBB dimensions with padding
   float half_width = obb.size.width / 2.0f + padding;
   float half_height = obb.size.height / 2.0f + padding;
   
   minE1 = -half_width;
   maxE1 = half_width;
   minE2 = -half_height;
   maxE2 = half_height;
   
   return 0;
 }
 
 int computeProjectionExtents(cv::Mat &labels, int region_label,
                               cv::Point centroid, double angle,
                               float &minE1, float &maxE1,
                               float &minE2, float &maxE2) {
   minE1 = 0;
   maxE1 = 0;
   minE2 = 0;
   maxE2 = 0;
   
   double cos_angle = cos(-angle);
   double sin_angle = sin(-angle);
   
   // Project each region pixel onto principal axes
   for (int i = 0; i < labels.rows; i++) {
     int *label_row = labels.ptr<int>(i);
     for (int j = 0; j < labels.cols; j++) {
       if (label_row[j] == region_label) {
         float dx = j - centroid.x;
         float dy = i - centroid.y;
         
         // Rotate by -angle to align with axes
         float proj_e1 = dx * cos_angle - dy * sin_angle;
         float proj_e2 = dx * sin_angle + dy * cos_angle;
         
         // Track min/max projections
         if (proj_e1 < minE1) minE1 = proj_e1;
         if (proj_e1 > maxE1) maxE1 = proj_e1;
         if (proj_e2 < minE2) minE2 = proj_e2;
         if (proj_e2 > maxE2) maxE2 = proj_e2;
       }
     }
   }
   
   // Add padding for consistency
   float padding = 10.0f;
   minE1 -= padding;
   maxE1 += padding;
   minE2 -= padding;
   maxE2 += padding;
   
   return 0;
 }
 
 int prepareForEigenspace(cv::Mat &src, cv::Mat &dst) {
  // Convert to grayscale if needed
  cv::Mat gray;
  if (src.channels() == 3) {
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
  } else {
    gray = src.clone();
  }
  
  // Stretch/resize directly to 64x64 (no padding, no aspect ratio preservation)
  cv::Mat resized;
  cv::resize(gray, resized, cv::Size(EIGENSPACE_SIZE, EIGENSPACE_SIZE));
  
  // Convert to float and flatten to 1x4096 vector
  resized.convertTo(resized, CV_32F);
  
  dst = resized.reshape(1, 1);
  
  return 0;
}
 
 int buildEigenspace(const std::vector<cv::Mat> &image_vectors,
                     EigenspaceData &eigenspace,
                     int num_components) {
   if (image_vectors.empty()) {
     return -1;
   }
   
   int num_images = image_vectors.size();
   int vector_length = image_vectors[0].cols;
   
   // Stack all image vectors into data matrix
   cv::Mat data_matrix(num_images, vector_length, CV_32F);
   for (int i = 0; i < num_images; i++) {
     image_vectors[i].copyTo(data_matrix.row(i));
   }
   
   // Compute PCA basis
   cv::PCA pca(data_matrix, cv::Mat(), cv::PCA::DATA_AS_ROW, num_components);
   
   // Store eigenspace components
   eigenspace.mean_image = pca.mean.clone();
   eigenspace.eigenvectors = pca.eigenvectors.clone();
   eigenspace.eigenvalues = pca.eigenvalues.clone();
   eigenspace.num_components = num_components;
   
   std::cout << "Built eigenspace with " << num_components 
             << " components from " << num_images << " images" << std::endl;
   
   return 0;
 }
 
 int projectIntoEigenspace(const cv::Mat &image_vector,
                           const EigenspaceData &eigenspace,
                           cv::Mat &projection) {
   // Validate dimensions
   if (image_vector.cols != eigenspace.mean_image.cols) {
     std::cerr << "Error: Image vector size mismatch" << std::endl;
     return -1;
   }
   
   // Center image by subtracting mean
   cv::Mat centered = image_vector - eigenspace.mean_image;
   
   // Project onto eigenvectors
   projection = centered * eigenspace.eigenvectors.t();
   
   return 0;
 }
 
 double computeEmbeddingDistance(const cv::Mat &embedding1,
                                 const cv::Mat &embedding2) {
   if (embedding1.cols != embedding2.cols) {
     return std::numeric_limits<double>::max();
   }
   
   // Compute sum of squared differences
   double sum = 0.0;
   for (int i = 0; i < embedding1.cols; i++) {
     double diff = embedding1.at<float>(0, i) - embedding2.at<float>(0, i);
     sum += diff * diff;
   }
   
   return sqrt(sum);
 }

 int classifyEigenspace(const cv::Mat &unknown_embedding,
                        const std::vector<EmbeddingFeature> &database,
                        std::string &predicted_label, double &distance,
                        double &confidence, double temperature) {
   if (database.empty()) {
     return -1;
   }

   // Compute distances to all embeddings
   std::vector<double> distances;
   std::vector<std::string> labels;
   
   double min_distance = std::numeric_limits<double>::max();
   std::string best_label = "";
   int best_idx = 0;
   
   for (size_t i = 0; i < database.size(); i++) {
     double d = computeEmbeddingDistance(unknown_embedding, database[i].embedding);
     distances.push_back(d);
     labels.push_back(database[i].label);
     
     if (d < min_distance) {
       min_distance = d;
       best_label = database[i].label;
       best_idx = i;
     }
   }

   // Compute softmax probabilities over all distances
   // Formula: p_i = exp(-d_i/T) / sum_j(exp(-d_j/T))
   // Temperature controls confidence spread (higher = less peaked)
   std::vector<double> exp_values;
   double sum_exp = 0.0;

   for (size_t i = 0; i < distances.size(); i++) {
     double exp_val = std::exp(-distances[i] / temperature);
     exp_values.push_back(exp_val);
     sum_exp += exp_val;
   }

   // Normalize to get probabilities
   std::vector<double> probabilities;
   for (size_t i = 0; i < exp_values.size(); i++) {
     probabilities.push_back(exp_values[i] / sum_exp);
   }
   
   // Return results
   predicted_label = best_label;
   distance = min_distance;
   confidence = probabilities[best_idx];  // Probability of predicted class
   
   return 0;
 }

 int saveEigenspace(const EigenspaceData &eigenspace, const std::string &prefix) {
   cv::FileStorage fs(prefix + "_eigenspace.yml", cv::FileStorage::WRITE);
   
   if (!fs.isOpened()) {
     std::cerr << "Error: Could not save eigenspace" << std::endl;
     return -1;
   }
   
   // Write all eigenspace components
   fs << "mean_image" << eigenspace.mean_image;
   fs << "eigenvectors" << eigenspace.eigenvectors;
   fs << "eigenvalues" << eigenspace.eigenvalues;
   fs << "num_components" << eigenspace.num_components;
   
   fs.release();
   std::cout << "Saved eigenspace to " << prefix << "_eigenspace.yml" << std::endl;
   
   return 0;
 }
 
 int loadEigenspace(EigenspaceData &eigenspace, const std::string &prefix) {
   cv::FileStorage fs(prefix + "_eigenspace.yml", cv::FileStorage::READ);
   
   if (!fs.isOpened()) {
     std::cerr << "Error: Could not load eigenspace" << std::endl;
     return -1;
   }
   
   // Read all eigenspace components
   fs["mean_image"] >> eigenspace.mean_image;
   fs["eigenvectors"] >> eigenspace.eigenvectors;
   fs["eigenvalues"] >> eigenspace.eigenvalues;
   fs["num_components"] >> eigenspace.num_components;
   
   fs.release();
   std::cout << "Loaded eigenspace from " << prefix << "_eigenspace.yml" << std::endl;
   
   return 0;
 }
 
 int saveEmbeddingDatabase(const std::vector<EmbeddingFeature> &database,
                           const std::string &filename) {
   cv::FileStorage fs(filename, cv::FileStorage::WRITE);
   
   if (!fs.isOpened()) {
     std::cerr << "Error: Could not save embedding database" << std::endl;
     return -1;
   }
   
   fs << "num_entries" << (int)database.size();
   
   // Write each labeled embedding
   for (size_t i = 0; i < database.size(); i++) {
     std::string label_key = "label_" + std::to_string(i);
     std::string embed_key = "embedding_" + std::to_string(i);
     
     fs << label_key << database[i].label;
     fs << embed_key << database[i].embedding;
   }
   
   fs.release();
   std::cout << "Saved " << database.size() << " embeddings to " << filename << std::endl;
   
   return 0;
 }
 
 int loadEmbeddingDatabase(std::vector<EmbeddingFeature> &database,
                           const std::string &filename) {
   database.clear();
   
   cv::FileStorage fs(filename, cv::FileStorage::READ);
   
   if (!fs.isOpened()) {
     std::cerr << "Error: Could not load embedding database" << std::endl;
     return -1;
   }
   
   int num_entries;
   fs["num_entries"] >> num_entries;
   
   // Read each labeled embedding
   for (int i = 0; i < num_entries; i++) {
     std::string label_key = "label_" + std::to_string(i);
     std::string embed_key = "embedding_" + std::to_string(i);
     
     EmbeddingFeature ef;
     fs[label_key] >> ef.label;
     fs[embed_key] >> ef.embedding;
     
     database.push_back(ef);
   }
   
   fs.release();
   std::cout << "Loaded " << database.size() << " embeddings from " << filename << std::endl;
   
   return database.size();
 }

 
 // NEW:
 int ensureCanonicalOrientation(cv::Mat &embimage, 
                                 cv::Mat *labels, 
                                 int region_label) {
   // Convert to grayscale if needed for analysis
   cv::Mat gray;
   if (embimage.channels() == 3) {
     cv::cvtColor(embimage, gray, cv::COLOR_BGR2GRAY);
   } else {
     gray = embimage.clone();
   }
   
   // Divide image into 4 quadrants
   int mid_x = gray.cols / 2;
   int mid_y = gray.rows / 2;
   
   // Calculate feature magnitude for each quadrant
   auto computeQuadrantFeature = [](const cv::Mat &quadrant) -> double {
     // Create binary mask for the quadrant
     cv::Mat binary = quadrant < 250;  // Object pixels (darker than 250)
     
     // Compute moments for this quadrant
     cv::Moments m = cv::moments(binary, false);
     
     if (m.m00 == 0) return 0.0;  // Empty quadrant
     
     // Calculate simple features
     double area = m.m00;
     double compactness = 0.0;
     
     // Calculate compactness if there's meaningful area
     if (area > 10) {
       std::vector<std::vector<cv::Point>> contours;
       cv::Mat temp = binary.clone();
       cv::findContours(temp, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
       if (!contours.empty()) {
         double perimeter = cv::arcLength(contours[0], true);
         compactness = (perimeter * perimeter) / (4 * CV_PI * area);
       }
     }
     
     // Calculate Hu moment 1 (scale invariant)
     double hu[7];
     cv::HuMoments(m, hu);
     double hu1 = std::abs(hu[0]);
     
     // Compute feature magnitude from [area, compactness, hu1]
     // Normalize area to [0,1] range based on quadrant size
     double norm_area = area / (quadrant.rows * quadrant.cols);
     
     // Calculate magnitude
     double magnitude = std::sqrt(norm_area * norm_area + 
                                  compactness * compactness + 
                                  hu1 * hu1);
     
     return magnitude;
   };
   
   // Extract quadrants
   cv::Rect tl_rect(0, 0, mid_x, mid_y);
   cv::Rect tr_rect(mid_x, 0, gray.cols - mid_x, mid_y);
   cv::Rect bl_rect(0, mid_y, mid_x, gray.rows - mid_y);
   cv::Rect br_rect(mid_x, mid_y, gray.cols - mid_x, gray.rows - mid_y);
   
   cv::Mat tl = gray(tl_rect);
   cv::Mat tr = gray(tr_rect);
   cv::Mat bl = gray(bl_rect);
   cv::Mat br = gray(br_rect);
   
   // Calculate feature magnitudes for each quadrant
   double mag_tl = computeQuadrantFeature(tl);
   double mag_tr = computeQuadrantFeature(tr);
   double mag_bl = computeQuadrantFeature(bl);
   double mag_br = computeQuadrantFeature(br);
   
   // Create a "signature" as [TL, TR, BL, BR]
   // We want to flip to a canonical orientation where TL has highest magnitude
   
   // Find which quadrant has the maximum magnitude
   double max_mag = std::max({mag_tl, mag_tr, mag_bl, mag_br});
   
   bool need_vertical_flip = false;
   bool need_horizontal_flip = false;
   
   // Determine flips needed to move max to top-left
   if (max_mag == mag_tr) {
     // Max is in top-right, flip horizontally
     need_horizontal_flip = true;
   } else if (max_mag == mag_bl) {
     // Max is in bottom-left, flip vertically
     need_vertical_flip = true;
   } else if (max_mag == mag_br) {
     // Max is in bottom-right, flip both
     need_vertical_flip = true;
     need_horizontal_flip = true;
   }
   // If max_mag == mag_tl, no flips needed
   
   // Apply flips
   if (need_vertical_flip) {
     cv::flip(embimage, embimage, 0);  // Vertical flip
   }
   if (need_horizontal_flip) {
     cv::flip(embimage, embimage, 1);  // Horizontal flip
   }
   
   return 0;
 }