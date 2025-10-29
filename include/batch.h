/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch processing orchestration for automated training and evaluation
 * from structured image folders.
 */

 #ifndef BATCH_H
 #define BATCH_H
 
 #include <string>
 
 /**
  * Main batch processing function
  * Orchestrates training, eigenspace building, and testing
  * @param base_folder_path Path to folder containing train/ and test/
  * @return 0 on success
  */
 int runBatchProcessing(const std::string &base_folder_path);
 
 #endif