/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch training operations for automated database building.
 * Processes folders of training images to extract features and prepare
 * embedding images. Supports 4-way rotation augmentation for robust
 * eigenspace learning with minimal samples per object.
 */

 #ifndef BATCH_TRAINING_H
 #define BATCH_TRAINING_H
 
 #include <string>
 #include <vector>
 
 /**
  * Structure containing results from batch processing operations.
  * Provides statistics and output paths for verification.
  */
 struct BatchProcessingResult {
   int train_samples_processed;       // Number of training images processed
   int test_samples_processed;        // Number of test images processed
   std::vector<std::string> unique_labels;  // List of unique object labels
   std::string database_path;         // Path to generated database file
   std::string evaluation_path;       // Path to evaluation results file
   bool success;                      // Overall success flag
 };
 
 /**
  * Processes training folder and builds feature database.
  * For each training image:
  *   1. Extracts 7-feature vector and saves to CSV database
  *   2. Segments and extracts largest region
  *   3. Computes orientation and oriented bounding box
  *   4. Prepares clean embedding image with background removed
  *   5. Generates 4 rotated versions (0°, 90°, 180°, 270°) for eigenspace
  * 
  * Outputs:
  *   - object_db.csv: Feature vectors for baseline classification
  *   - train_*.jpg: Prepared embedding images for eigenspace building
  *   - debug_64x64_*.jpg: Verification images showing final preprocessing
  * 
  * @param train_folder_path Path to folder containing training images
  * @param output_folder_path Path to save database and embedding images
  * @param result Output processing result with statistics
  * @return 0 on success, -1 on error
  */
 int processTrainingFolder(const std::string &train_folder_path,
                          const std::string &output_folder_path,
                          BatchProcessingResult &result);
 
 #endif