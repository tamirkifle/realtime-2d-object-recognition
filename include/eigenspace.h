/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Eigenspace-based one-shot classification using PCA.
 * Provides functions to build eigenspace from training images,
 * project images into eigenspace, and classify using embeddings.
 */

 #ifndef EIGENSPACE_H
 #define EIGENSPACE_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <vector>
 #include "database.h"
 
 #define EIGENSPACE_SIZE 64
 #define NUM_EIGENVALUES 20
 
 struct EigenspaceData {
   cv::Mat mean_image;
   cv::Mat eigenvectors;
   cv::Mat eigenvalues;
   int num_components;
 };
 
 struct EmbeddingFeature {
   std::string label;
   cv::Mat embedding;
 };
 
 /**
  * Creates image with background removed (replaced with white)
  * @param src Original image
  * @param labels Label map from segmentation
  * @param region_label Region to keep
  * @param dst Output image with white background
  * @return 0 on success
  */
 int createBackgroundRemovedImage(cv::Mat &src, cv::Mat &labels, int region_label,
                                  cv::Mat &dst);
 
 /**
  * Computes projection extents from oriented bounding box
  * Uses OBB dimensions directly for consistent cropping
  * @param obb Oriented bounding box
  * @param minE1 Output: min extent along primary axis
  * @param maxE1 Output: max extent along primary axis
  * @param minE2 Output: min extent along secondary axis
  * @param maxE2 Output: max extent along secondary axis
  * @param padding Padding to add on all sides
  * @return 0 on success
  */
 int computeExtentsFromOBB(const cv::RotatedRect &obb,
                           float &minE1, float &maxE1,
                           float &minE2, float &maxE2,
                           float padding);
 
 /**
  * Prepares image for embedding extraction (from utilities.cpp)
  * Rotates and crops region based on orientation
  * Attribution: Bruce A. Maxwell
  */
 void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, 
                         int cx, int cy, float theta, 
                         float minE1, float maxE1, float minE2, float maxE2, 
                         int debug);
 
 /**
  * Computes projection extents along principal axes
  * @param labels Label map
  * @param region_label Region to analyze
  * @param centroid Region centroid
  * @param angle Orientation angle
  * @param minE1 Output: min extent along primary axis
  * @param maxE1 Output: max extent along primary axis
  * @param minE2 Output: min extent along secondary axis
  * @param maxE2 Output: max extent along secondary axis
  * @return 0 on success
  */
 int computeProjectionExtents(cv::Mat &labels, int region_label,
                               cv::Point centroid, double angle,
                               float &minE1, float &maxE1,
                               float &minE2, float &maxE2);
 
 /**
  * Prepares image for eigenspace (resize to 64x64 with aspect ratio preservation)
  * @param src Input image (any size)
  * @param dst Output flattened vector (1 x 4096)
  * @return 0 on success
  */
 int prepareForEigenspace(cv::Mat &src, cv::Mat &dst);
 
 /**
  * Builds eigenspace from training images
  * @param image_vectors Vector of flattened training images (each 1x4096)
  * @param eigenspace Output eigenspace data
  * @param num_components Number of principal components to keep
  * @return 0 on success
  */
 int buildEigenspace(const std::vector<cv::Mat> &image_vectors,
                     EigenspaceData &eigenspace,
                     int num_components);
 
 /**
  * Projects image into eigenspace
  * @param image_vector Flattened image vector (1x4096)
  * @param eigenspace Eigenspace data
  * @param projection Output projection coefficients
  * @return 0 on success
  */
 int projectIntoEigenspace(const cv::Mat &image_vector,
                           const EigenspaceData &eigenspace,
                           cv::Mat &projection);
 
 /**
  * Computes sum-squared difference between two embeddings
  * @param embedding1 First embedding
  * @param embedding2 Second embedding
  * @return Sum-squared difference
  */
 double computeEmbeddingDistance(const cv::Mat &embedding1,
                                 const cv::Mat &embedding2);
 
 /**
  * Classifies using eigenspace embeddings
  * @param unknown_embedding Unknown object's embedding
  * @param database Database of labeled embeddings
  * @param predicted_label Output predicted label
  * @param distance Output distance to nearest neighbor
  * @return 0 on success
  */
 int classifyEigenspace(const cv::Mat &unknown_embedding,
                        const std::vector<EmbeddingFeature> &database,
                        std::string &predicted_label,
                        double &distance);
 
 /**
  * Saves eigenspace to files
  * @param eigenspace Eigenspace data
  * @param prefix File prefix (e.g., "../data/eigenspace")
  * @return 0 on success
  */
 int saveEigenspace(const EigenspaceData &eigenspace, const std::string &prefix);
 
 /**
  * Loads eigenspace from files
  * @param eigenspace Output eigenspace data
  * @param prefix File prefix
  * @return 0 on success
  */
 int loadEigenspace(EigenspaceData &eigenspace, const std::string &prefix);
 
 /**
  * Saves embedding database to file
  * @param database Vector of labeled embeddings
  * @param filename Output file
  * @return 0 on success
  */
 int saveEmbeddingDatabase(const std::vector<EmbeddingFeature> &database,
                           const std::string &filename);
 
 /**
  * Loads embedding database from file
  * @param database Output vector of labeled embeddings
  * @param filename Input file
  * @return Number of entries loaded
  */
 int loadEmbeddingDatabase(std::vector<EmbeddingFeature> &database,
                           const std::string &filename);
 
 #endif