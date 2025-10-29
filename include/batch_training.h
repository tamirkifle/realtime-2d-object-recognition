/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch training operations for automated database building.
 */

 #ifndef BATCH_TRAINING_H
 #define BATCH_TRAINING_H
 
 #include <string>
 #include <vector>
 
 struct BatchProcessingResult {
   int train_samples_processed;
   int test_samples_processed;
   std::vector<std::string> unique_labels;
   std::string database_path;
   std::string evaluation_path;
   bool success;
 };
 
 /**
  * Processes training folder and builds database
  * @param train_folder_path Path to training folder
  * @param output_folder_path Path to save database and embeddings
  * @param result Output processing result
  * @return 0 on success
  */
 int processTrainingFolder(const std::string &train_folder_path,
                          const std::string &output_folder_path,
                          BatchProcessingResult &result);
 
 #endif