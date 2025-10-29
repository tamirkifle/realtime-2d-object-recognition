/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch testing operations for automated evaluation.
 */

 #ifndef BATCH_TESTING_H
 #define BATCH_TESTING_H
 
 #include <string>
 #include "batch_training.h"
 
 /**
  * Processes test folder and generates evaluation results
  * @param test_folder_path Path to test folder
  * @param database_path Path to object database
  * @param eigenspace_prefix Prefix for eigenspace files
  * @param embedding_db_path Path to embedding database
  * @param evaluation_path Output path for evaluation results
  * @param result Output processing result
  * @return 0 on success
  */
 int processTestFolder(const std::string &test_folder_path,
                      const std::string &database_path,
                      const std::string &eigenspace_prefix,
                      const std::string &embedding_db_path,
                      const std::string &evaluation_path,
                      BatchProcessingResult &result);
 
 #endif