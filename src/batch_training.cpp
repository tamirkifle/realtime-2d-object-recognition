/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of batch training operations.
 * Processes training folder to extract features for baseline classification
 * and prepare 64x64 embedding images with 4-way rotation augmentation for
 * robust eigenspace learning. Uses shared preparation logic for consistency.
 */

 #include "batch_training.h"
 #include "batch_utils.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "segmentation.h"
 #include "features.h"
 #include "database.h"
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
     
     // Use shared training image preparation logic
     status = prepareTrainingImages(bi.image, bi.label, train_images_dir, 
                                    "train_" + base_filename, false, 5, 3, 0.5);
     
     if (status != 0) {
       std::cerr << "  Warning: Could not prepare training images for " << bi.filename << std::endl;
       continue;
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