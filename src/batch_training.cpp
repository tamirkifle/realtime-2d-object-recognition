/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch training operations.
 * Processes training folder to extract features for baseline classification
 * and prepare embedding images with 4-way rotation augmentation for robust
 * eigenspace learning. Creates both database entries and prepared images.
 * All training images stored in organized train_images subdirectory.
 */

 #include "batch_training.h"
 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "database.h"
 #include "eigenspace.h"
 #include <iostream>
 #include <set>
 #include <sstream>
 
 int processTrainingFolder(const std::string &train_folder_path,
                          const std::string &output_folder_path,
                          BatchProcessingResult &result) {
   result.train_samples_processed = 0;
   result.success = false;
   
   // Load all training images from folder
   std::vector<BatchImage> train_images;
   int count = loadImagesFromDirectory(train_folder_path, train_images);
   
   if (count <= 0) {
     std::cerr << "Error: No training images found in " << train_folder_path << std::endl;
     return -1;
   }
   
   std::cout << "\n========== BATCH TRAINING ==========" << std::endl;
   std::cout << "Loaded " << count << " training images" << std::endl;
   
   // Create train_images subdirectory for organized storage
   std::string train_images_dir = output_folder_path + "/train_images";
   if (createDirectoryIfNotExists(train_images_dir) != 0) {
     std::cerr << "Error: Could not create train_images directory" << std::endl;
     return -1;
   }
   
   // Create output database file
   std::string database_path = output_folder_path + "/object_db.csv";
   result.database_path = database_path;
   
   createDatabase(database_path);
   
   // Track unique labels for statistics
   std::set<std::string> labels_set;
   
   // Process each training image
   for (auto &bi : train_images) {
     std::cout << "\nProcessing: " << bi.filename << " (label: " << bi.label << ")" << std::endl;
     
     // Step 1: Extract features for baseline classification
     FeatureVector features;
     int status = processImageForFeatures(bi.image, features, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not extract features from " << bi.filename << std::endl;
       continue;
     }
     
     // Save feature vector to baseline database
     writeFeatureToDatabase(database_path, bi.label, features);
     
     // Step 2: Prepare embedding images for eigenspace training
     std::string base_filename = bi.filename.substr(0, bi.filename.find_last_of('.'));
     
     // Threshold image to separate object from background
     cv::Mat thresholded;
     thresholdPipeline(bi.image, thresholded, false, -1);
     
     // Clean up binary image with morphological operations
     cv::Mat cleaned;
     morphCleanup(thresholded, cleaned, 5, 3);
     
     // Segment image into regions
     cv::Mat labels, stats, centroids;
     connectedComponents(cleaned, labels, stats, centroids);
     
     // Filter regions by minimum area
     int total_pixels = bi.image.rows * bi.image.cols;
     int min_region_area = static_cast<int>(total_pixels * 0.5 / 100.0);
     
     std::vector<int> valid_labels;
     filterRegionsByArea(labels, stats, min_region_area, valid_labels);
     
     if (!valid_labels.empty()) {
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
       createBackgroundRemovedImage(bi.image, labels, largest.label, clean_image);
       
       // Prepare embedding image (rotated and cropped)
       cv::Mat embimage;
       prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                         largest.centroid.y, angle,
                         minE1, maxE1, minE2, maxE2, 0);
       
       // Generate 4 rotated versions for augmentation (0°, 90°, 180°, 270°)
       for (int rotation = 0; rotation < 4; rotation++) {
         cv::Mat rotated_embimage;
         rotateImage90Increments(embimage, rotated_embimage, rotation);
         
         // Save rotated embedding image to train_images subdirectory
         std::ostringstream embed_filename;
         embed_filename << train_images_dir << "/train_" << base_filename 
                        << "_r" << (rotation * 90) << ".jpg";
         
         cv::imwrite(embed_filename.str(), rotated_embimage);
         std::cout << "  Rotation " << (rotation * 90) << "°: Saved " 
                   << embed_filename.str() << " (" << rotated_embimage.cols 
                   << "x" << rotated_embimage.rows << ")" << std::endl;
         
         // Prepare and save 64x64 debug visualization to train_images subdirectory
         cv::Mat image_vector;
         prepareForEigenspace(rotated_embimage, image_vector);
         cv::Mat final_64x64 = image_vector.reshape(1, 64);
         final_64x64.convertTo(final_64x64, CV_8U);
         
         std::ostringstream debug_filename;
         debug_filename << train_images_dir << "/debug_64x64_" << base_filename 
                        << "_r" << (rotation * 90) << ".jpg";
         cv::imwrite(debug_filename.str(), final_64x64);
         std::cout << "    Saved 64x64: " << debug_filename.str() << std::endl;
       }
     } else {
       std::cerr << "  Warning: No valid regions found in " << bi.filename << std::endl;
     }
     
     labels_set.insert(bi.label);
     result.train_samples_processed++;
   }
   
   // Populate unique labels list
   for (const auto &label : labels_set) {
     result.unique_labels.push_back(label);
   }
   
   // Display summary statistics
   std::cout << "Processed " << result.train_samples_processed << " training samples" << std::endl;
   std::cout << "Unique labels: " << result.unique_labels.size() << std::endl;
   std::cout << "Training images stored in: " << train_images_dir << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   result.success = true;
   return 0;
 }