/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Batch testing operations for automated evaluation.
 * Processes folders of test images through both baseline and eigenspace
 * classifiers, recording results for confusion matrix generation and
 * accuracy analysis. Ground truth labels extracted from filenames.
 */

 #ifndef BATCH_TESTING_H
 #define BATCH_TESTING_H
 
 #include <string>
 #include "batch_training.h"
 
 /**
  * Processes test folder and generates evaluation results.
  * For each test image:
  *   1. Extracts features for baseline classification
  *   2. Classifies using nearest-neighbor with scaled Euclidean distance
  *   3. Projects into eigenspace for eigenspace classification (if available)
  *   4. Records both results with ground truth label from filename
  * 
  * Results saved to CSV with columns:
  *   - true_label: Ground truth from filename
  *   - predicted_label: System's prediction
  *   - distance: Distance metric value
  *   - confidence: Classification confidence
  *   - classifier: Which classifier made prediction (baseline/eigenspace)
  * 
  * @param test_folder_path Path to folder containing test images
  * @param database_path Path to baseline feature database
  * @param eigenspace_prefix Prefix for eigenspace YAML files
  * @param embedding_db_path Path to eigenspace embedding database
  * @param evaluation_path Output path for evaluation results CSV
  * @param result Output processing result with statistics
  * @return 0 on success, -1 on error
  */
 int processTestFolder(const std::string &test_folder_path,
                      const std::string &database_path,
                      const std::string &eigenspace_prefix,
                      const std::string &embedding_db_path,
                      const std::string &evaluation_path,
                      BatchProcessingResult &result);
 
 #endif