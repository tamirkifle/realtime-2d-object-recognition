/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Utility functions for batch processing operations.
 * Provides common functionality for loading images from directories,
 * extracting features from images, rotating images for augmentation,
 * parsing filenames for object labels, directory management, and
 * preparing 64x64 training images for eigenspace.
 */

 #ifndef BATCH_UTILS_H
 #define BATCH_UTILS_H
 
 #include <string>
 #include <vector>
 #include <opencv2/opencv.hpp>
 #include "features.h"
 
 /**
  * Structure representing a batch image with metadata.
  * Stores image data along with file information and extracted label.
  */
 struct BatchImage {
   std::string filepath;    // Full path to image file
   std::string filename;    // Filename without path
   std::string label;       // Object label extracted from filename
   cv::Mat image;           // Loaded image data
 };
 
 /**
  * Creates directory if it doesn't exist.
  * Handles nested directory creation automatically.
  * 
  * @param path Directory path to create
  * @return 0 on success, -1 on error
  */
 int createDirectoryIfNotExists(const std::string &path);
 
 /**
  * Extracts object label from filename by removing digits and extension.
  * Used to automatically label training and test images from filenames.
  * 
  * Examples:
  *   "key01.png" -> "key"
  *   "scissors002.jpg" -> "scissors"
  *   "notebook_03.png" -> "notebook_"
  * 
  * @param filename Input filename (with or without path)
  * @return Extracted label string
  */
 std::string extractLabelFromFilename(const std::string &filename);
 
 /**
  * Rotates image by 90° increments for augmentation.
  * Useful for creating multiple training samples from single image.
  * 
  * @param src Input image
  * @param dst Output rotated image
  * @param num_rotations Number of 90° clockwise rotations (0, 1, 2, or 3)
  * @return 0 on success
  */
 int rotateImage90Increments(const cv::Mat &src, cv::Mat &dst, int num_rotations);
 
 /**
  * Loads all images from a directory.
  * Scans directory for image files (.png, .jpg, .jpeg, .bmp),
  * loads each image, and extracts label from filename.
  * Results are sorted alphabetically by filename.
  * 
  * @param directory_path Path to directory containing images
  * @param images Output vector of BatchImage structures
  * @return Number of images loaded, -1 on error
  */
 int loadImagesFromDirectory(const std::string &directory_path,
                             std::vector<BatchImage> &images);
 
 /**
  * Processes single image to extract features using complete pipeline.
  * Applies thresholding, morphological cleanup, segmentation, and
  * feature extraction. Returns features for largest detected region.
  * 
  * @param image Input image (will be modified by processing pipeline)
  * @param features Output feature vector
  * @param use_saturation Whether to use saturation enhancement in thresholding
  * @param morph_close_size Closing kernel size for morphological cleanup
  * @param morph_open_size Opening kernel size for morphological cleanup
  * @param min_area_percent Minimum region area as percentage of frame
  * @return 0 on success, -1 if no valid region found
  */
 int processImageForFeatures(cv::Mat &image, FeatureVector &features,
                             bool use_saturation,
                             int morph_close_size,
                             int morph_open_size,
                             float min_area_percent);
 
 /**
  * Prepares 64x64 training images with 4-way rotation augmentation.
  * Complete pipeline: segments region, computes orientation, creates clean
  * background-removed image, generates 4 rotations, prepares for eigenspace,
  * and saves as 64x64 grayscale images ready for PCA.
  * 
  * @param image Input image containing object
  * @param label Object label for filename generation
  * @param output_dir Directory to save training images
  * @param filename_prefix Prefix for output files (e.g., "train_spoon01" or "train_spoon_TIMESTAMP")
  * @param use_saturation Whether to use saturation enhancement in thresholding
  * @param morph_close_size Closing kernel size for morphological cleanup
  * @param morph_open_size Opening kernel size for morphological cleanup
  * @param min_area_percent Minimum region area as percentage of frame
  * @return 0 on success, -1 if no valid region found
  */
 int prepareTrainingImages(cv::Mat &image, 
                          const std::string &label,
                          const std::string &output_dir,
                          const std::string &filename_prefix,
                          bool use_saturation = false,
                          int morph_close_size = 5,
                          int morph_open_size = 3,
                          float min_area_percent = 0.5f);
 
 #endif