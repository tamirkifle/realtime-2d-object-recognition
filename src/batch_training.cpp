/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch training operations.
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
   
   std::vector<BatchImage> train_images;
   int count = loadImagesFromDirectory(train_folder_path, train_images);
   
   if (count <= 0) {
     std::cerr << "Error: No training images found in " << train_folder_path << std::endl;
     return -1;
   }
   
   std::cout << "\n========== BATCH TRAINING ==========" << std::endl;
   std::cout << "Loaded " << count << " training images" << std::endl;
   
   std::string database_path = output_folder_path + "/object_db.csv";
   result.database_path = database_path;
   
   createDatabase(database_path);
   
   std::set<std::string> labels_set;
   
   for (auto &bi : train_images) {
     std::cout << "\nProcessing: " << bi.filename << " (label: " << bi.label << ")" << std::endl;
     
     FeatureVector features;
     int status = processImageForFeatures(bi.image, features, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not extract features from " << bi.filename << std::endl;
       continue;
     }
     
     writeFeatureToDatabase(database_path, bi.label, features);
     
     std::string base_filename = bi.filename.substr(0, bi.filename.find_last_of('.'));
     
     cv::Mat thresholded;
     thresholdPipeline(bi.image, thresholded, false, -1);
     
     cv::Mat cleaned;
     morphCleanup(thresholded, cleaned, 5, 3);
     
     cv::Mat labels, stats, centroids;
     connectedComponents(cleaned, labels, stats, centroids);
     
     int total_pixels = bi.image.rows * bi.image.cols;
     int min_region_area = static_cast<int>(total_pixels * 0.5 / 100.0);
     
     std::vector<int> valid_labels;
     filterRegionsByArea(labels, stats, min_region_area, valid_labels);
     
     if (!valid_labels.empty()) {
       std::vector<RegionStats> region_stats;
       extractRegionStats(labels, stats, centroids, valid_labels, region_stats);
       
       std::sort(region_stats.begin(), region_stats.end(),
                 [](const RegionStats &a, const RegionStats &b) {
                   return a.area > b.area;
                 });
       
       RegionStats largest = region_stats[0];
       
       cv::Moments moments = computeCentralMoments(labels, largest.label);
       double angle = computeOrientationAngle(moments);
       cv::RotatedRect obb = computeOrientedBoundingBox(labels, largest.label,
                                                         largest.centroid, angle);
       
       float minE1, maxE1, minE2, maxE2;
       computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
       
       std::cout << "  Angle: " << (angle * 180.0 / M_PI) << " deg"
                 << ", OBB: " << obb.size.width << "x" << obb.size.height << std::endl;
       
       cv::Mat clean_image;
       createBackgroundRemovedImage(bi.image, labels, largest.label, clean_image);
       
       cv::Mat embimage;
       prepEmbeddingImage(clean_image, embimage, largest.centroid.x,
                         largest.centroid.y, angle,
                         minE1, maxE1, minE2, maxE2, 0);
       
       for (int rotation = 0; rotation < 4; rotation++) {
         cv::Mat rotated_embimage;
         rotateImage90Increments(embimage, rotated_embimage, rotation);
         
         std::ostringstream embed_filename;
         embed_filename << output_folder_path << "/train_" << base_filename 
                        << "_r" << (rotation * 90) << ".jpg";
         
         cv::imwrite(embed_filename.str(), rotated_embimage);
         std::cout << "  Rotation " << (rotation * 90) << "°: Saved " 
                   << embed_filename.str() << " (" << rotated_embimage.cols 
                   << "x" << rotated_embimage.rows << ")" << std::endl;
         
         cv::Mat image_vector;
         prepareForEigenspace(rotated_embimage, image_vector);
         cv::Mat final_64x64 = image_vector.reshape(1, 64);
         final_64x64.convertTo(final_64x64, CV_8U);
         
         std::ostringstream debug_filename;
         debug_filename << output_folder_path << "/debug_64x64_" << base_filename 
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
   
   for (const auto &label : labels_set) {
     result.unique_labels.push_back(label);
   }
   
   std::cout << "Processed " << result.train_samples_processed << " training samples" << std::endl;
   std::cout << "Unique labels: " << result.unique_labels.size() << std::endl;
   std::cout << "====================================\n" << std::endl;
   
   result.success = true;
   return 0;
 }