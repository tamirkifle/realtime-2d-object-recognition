/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Eigenspace-based one-shot classification using PCA.
 * Provides functions to build eigenspace from training images,
 * project images into eigenspace, and classify using embeddings.
 * Enables recognition with minimal training samples per object.
 */

 #ifndef EIGENSPACE_H
 #define EIGENSPACE_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <vector>
 #include "database.h"
 
 #define EIGENSPACE_SIZE 64          // Dimension of square embedding images
 #define NUM_EIGENVALUES 20          // Number of principal components to retain
 #define DEFAULT_SOFTMAX_TEMPERATURE 1000.0  // Default temperature for softmax
 
 /**
  * Structure containing eigenspace representation (PCA basis).
  */
 struct EigenspaceData {
   cv::Mat mean_image;        // Mean of all training images (1 x 4096)
   cv::Mat eigenvectors;      // Principal components (K x 4096)
   cv::Mat eigenvalues;       // Eigenvalues for each component (K x 1)
   int num_components;        // Number of components retained (K)
 };
 
 /**
  * Structure pairing an object label with its eigenspace embedding.
  */
 struct EmbeddingFeature {
   std::string label;         // Object label
   cv::Mat embedding;         // Projection coefficients (1 x K)
 };
 
 /**
  * Creates image with background removed (replaced with white).
  * Isolates region by masking out all pixels not belonging to it.
  * 
  * @param src Original image
  * @param labels Label map from segmentation
  * @param region_label Region to keep
  * @param dst Output image with white background
  * @return 0 on success
  */
 int createBackgroundRemovedImage(cv::Mat &src, cv::Mat &labels, int region_label,
                                  cv::Mat &dst);
 
 /**
  * Computes projection extents from oriented bounding box.
  * Uses OBB dimensions directly for consistent cropping across all images.
  * 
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
  * Prepares image for embedding extraction.
  * Rotates and crops region based on orientation to create normalized view.
  * Attribution: Based on code by Bruce A. Maxwell.
  * 
  * @param frame Input frame
  * @param embimage Output embedding image
  * @param cx Centroid x coordinate
  * @param cy Centroid y coordinate
  * @param theta Orientation angle
  * @param minE1 Min extent along primary axis
  * @param maxE1 Max extent along primary axis
  * @param minE2 Min extent along secondary axis
  * @param maxE2 Max extent along secondary axis
  * @param debug Show debug windows if non-zero
  */
 void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, 
                         int cx, int cy, float theta, 
                         float minE1, float maxE1, float minE2, float maxE2, 
                         int debug);
 
 /**
  * Computes projection extents along principal axes.
  * Alternative to OBB-based method using pixel-level projection.
  * 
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
  * Prepares image for eigenspace by resizing to 64x64.
  * Preserves aspect ratio with padding, converts to grayscale,
  * and flattens to 1x4096 vector.
  * 
  * @param src Input image (any size, any channels)
  * @param dst Output flattened vector (1 x 4096, CV_32F)
  * @return 0 on success
  */
 int prepareForEigenspace(cv::Mat &src, cv::Mat &dst);
 
 /**
  * Builds eigenspace from training images using PCA.
  * Computes mean image and principal components from training set.
  * 
  * @param image_vectors Vector of flattened training images (each 1 x 4096)
  * @param eigenspace Output eigenspace data
  * @param num_components Number of principal components to keep (typically 20)
  * @return 0 on success, -1 if insufficient training data
  */
 int buildEigenspace(const std::vector<cv::Mat> &image_vectors,
                     EigenspaceData &eigenspace,
                     int num_components);
 
 /**
  * Projects image into eigenspace.
  * Centers image by subtracting mean, then projects onto eigenvectors.
  * 
  * @param image_vector Flattened image vector (1 x 4096)
  * @param eigenspace Eigenspace data
  * @param projection Output projection coefficients (1 x K)
  * @return 0 on success, -1 on dimension mismatch
  */
 int projectIntoEigenspace(const cv::Mat &image_vector,
                           const EigenspaceData &eigenspace,
                           cv::Mat &projection);
 
 /**
  * Computes sum-squared difference between two embeddings.
  * Used as distance metric for eigenspace classification.
  * 
  * @param embedding1 First embedding (1 x K)
  * @param embedding2 Second embedding (1 x K)
  * @return Sum-squared difference (lower = more similar)
  */
 double computeEmbeddingDistance(const cv::Mat &embedding1,
                                 const cv::Mat &embedding2);
 
 /**
  * Classifies using eigenspace embeddings.
  * Finds nearest neighbor in embedding database using sum-squared distance.
  * 
  * @param unknown_embedding Unknown object's embedding (1 x K)
  * @param database Database of labeled embeddings
  * @param predicted_label Output predicted label
  * @param distance Output distance to nearest neighbor
  * @return 0 on success, -1 if database empty
  */
 int classifyEigenspace(const cv::Mat &unknown_embedding,
                        const std::vector<EmbeddingFeature> &database,
                        std::string &predicted_label, double &distance,
                        double &confidence,
                        double temperature = DEFAULT_SOFTMAX_TEMPERATURE);

 /**
  * Saves eigenspace to YAML file.
  * Stores mean image, eigenvectors, eigenvalues, and component count.
  * 
  * @param eigenspace Eigenspace data to save
  * @param prefix File prefix (e.g., "../data/eigenspace")
  * @return 0 on success, -1 on file error
  */
 int saveEigenspace(const EigenspaceData &eigenspace, const std::string &prefix);
 
 /**
  * Loads eigenspace from YAML file.
  * Reads mean image, eigenvectors, eigenvalues, and component count.
  * 
  * @param eigenspace Output eigenspace data
  * @param prefix File prefix (e.g., "../data/eigenspace")
  * @return 0 on success, -1 on file error
  */
 int loadEigenspace(EigenspaceData &eigenspace, const std::string &prefix);
 
 /**
  * Saves embedding database to YAML file.
  * Stores all labeled embeddings for eigenspace classification.
  * 
  * @param database Vector of labeled embeddings
  * @param filename Output file path
  * @return 0 on success, -1 on file error
  */
 int saveEmbeddingDatabase(const std::vector<EmbeddingFeature> &database,
                           const std::string &filename);
 
 /**
  * Loads embedding database from YAML file.
  * Reads all labeled embeddings for eigenspace classification.
  * 
  * @param database Output vector of labeled embeddings
  * @param filename Input file path
  * @return Number of entries loaded, -1 on file error
  */
 int loadEmbeddingDatabase(std::vector<EmbeddingFeature> &database,
                           const std::string &filename);
 
/**
 * Ensures canonical orientation by flipping image if needed.
 * Analyzes mass distribution and flips vertically to ensure
 * the heavier half is always on top (or bottom consistently).
 * 
 * @param embimage Input/output embedding image
 * @param labels Label map in rotated space (optional, for region-specific analysis)
 * @param region_label Region label (optional)
 * @return 0 on success
 */
int ensureCanonicalOrientation(cv::Mat &embimage, 
                                cv::Mat *labels = nullptr, 
                                int region_label = -1);                           
 #endif