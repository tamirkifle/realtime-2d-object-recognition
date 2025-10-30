/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch processing orchestration for automated training and evaluation.
 * Coordinates complete workflow from structured image folders through training,
 * eigenspace building, testing, and confusion matrix generation. Designed for
 * hands-off processing of large datasets.
 */

 #ifndef BATCH_H
 #define BATCH_H
 
 #include <string>
 
 /**
  * Main batch processing function orchestrating complete workflow.
  * Processes train/ subfolder to build database and eigenspace,
  * then processes test/ subfolder to generate evaluation results.
  * Automatically displays confusion matrix comparison at completion.
  * 
  * Expected folder structure:
  *   base_folder/
  *     train/
  *       object1_01.png
  *       object1_02.png
  *       object2_01.png
  *       ...
  *     test/
  *       object1_03.png
  *       object2_02.png
  *       ...
  * 
  * @param base_folder_path Path to folder containing train/ and test/ subfolders
  * @return 0 on success, -1 on error
  */
 int runBatchProcessing(const std::string &base_folder_path);
 
 #endif