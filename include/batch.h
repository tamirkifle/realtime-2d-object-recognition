/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Batch processing for automated training and evaluation
 * from structured image folders. Supports train/test split with
 * automatic label extraction from filenames.
 */

 #ifndef BATCH_H
 #define BATCH_H
 
 #include <string>
 #include <vector>
 #include <opencv2/opencv.hpp>
 #include "features.h"
 #include "database.h"
 #include "evaluation.h"
 
 struct BatchImage {
   std::string filepath;
   std::string filename;
   std::string label;
   cv::Mat image;
 };
 
 struct BatchProcessingResult {
   int train_samples_processed;
   int test_samples_processed;
   std::vector<std::string> unique_labels;
   std::string database_path;
   std::string evaluation_path;
   bool success;
 };
 
 /**
  * Extracts label from filename (removes digits and extension)
  * Example: "key01.png" -> "key", "scissors002.jpg" -> "scissors"
  * @param filename Input filename
  * @return Extracted label
  */
 std::string extractLabelFromFilename(const std::string &filename);
 
 /**
  * Loads all images from a directory
  * @param directory_path Path to directory
  * @param images Output vector of BatchImage structures
  * @return Number of images loaded
  */
 int loadImagesFromDirectory(const std::string &directory_path,
                             std::vector<BatchImage> &images);
 
 /**
  * Processes single image to extract features
  * @param image Input image
  * @param features Output feature vector
  * @param use_saturation Whether to use saturation enhancement
  * @param morph_close_size Closing kernel size
  * @param morph_open_size Opening kernel size
  * @param min_area_percent Minimum region area threshold
  * @return 0 on success, -1 if no valid region found
  */
 int processImageForFeatures(cv::Mat &image, FeatureVector &features,
                             bool use_saturation = false,
                             int morph_close_size = 5,
                             int morph_open_size = 3,
                             float min_area_percent = 0.5);
 
 /**
  * Saves prepared embedding image for eigenspace training
  * @param image Input image
  * @param label Object label
  * @param output_path Output directory path
  * @param use_saturation Whether to use saturation enhancement
  * @param morph_close_size Closing kernel size
  * @param morph_open_size Opening kernel size
  * @param min_area_percent Minimum region area threshold
  * @return 0 on success, -1 on error
  */
 int savePreparedEmbeddingImage(cv::Mat &image, const std::string &label,
                                const std::string &output_path,
                                bool use_saturation = false,
                                int morph_close_size = 5,
                                int morph_open_size = 3,
                                float min_area_percent = 0.5);
 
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
 
 /**
  * Main batch processing function
  * @param base_folder_path Path to folder containing train/ and test/
  * @return 0 on success
  */
 int runBatchProcessing(const std::string &base_folder_path);
 
 #endif