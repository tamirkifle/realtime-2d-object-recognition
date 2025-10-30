/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Connected components analysis and region segmentation.
 * Provides functions for identifying regions, filtering by size,
 * computing region statistics, and creating colored visualizations.
 */

 #ifndef SEGMENTATION_H
 #define SEGMENTATION_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 #include <map>
 
 /**
  * Structure containing statistics for a single segmented region.
  */
 struct RegionStats {
   int label;                 // Unique region identifier
   int area;                  // Region area in pixels
   cv::Point centroid;        // Region center point
   cv::Rect bbox;             // Axis-aligned bounding box
   bool touches_border;       // Whether region touches image border
 };
 
 /**
  * Performs connected components analysis on binary image.
  * Uses 8-connectivity to find distinct regions.
  * 
  * @param src Input binary image (CV_8UC1, 0=background, 255=object)
  * @param labels Output label map (CV_32S, each region has unique ID)
  * @param stats Output statistics matrix for each region
  * @param centroids Output centroids matrix for each region
  * @return Number of regions found (including background at label 0)
  */
 int connectedComponents(cv::Mat &src, cv::Mat &labels, cv::Mat &stats, 
                         cv::Mat &centroids);
 
 /**
  * Filters regions by minimum area threshold.
  * Excludes background (label 0) and regions below minimum size.
  * 
  * @param labels Input label map (CV_32S)
  * @param stats Region statistics from connectedComponentsWithStats
  * @param min_area Minimum area in pixels to keep
  * @param valid_labels Output vector of labels that pass filter
  * @return Number of valid regions (excluding background)
  */
 int filterRegionsByArea(cv::Mat &labels, cv::Mat &stats, int min_area,
                         std::vector<int> &valid_labels);
 
 /**
  * Extracts detailed statistics for valid regions.
  * Converts OpenCV stats matrices into convenient RegionStats structures.
  * 
  * @param labels Label map (CV_32S)
  * @param stats Region statistics from OpenCV
  * @param centroids Region centroids from OpenCV
  * @param valid_labels Vector of region IDs to process
  * @param region_stats Output vector of RegionStats structures
  * @return 0 on success
  */
 int extractRegionStats(cv::Mat &labels, cv::Mat &stats, cv::Mat &centroids,
                        std::vector<int> &valid_labels,
                        std::vector<RegionStats> &region_stats);
 
 /**
  * Checks if region touches image border.
  * Useful for filtering out incomplete objects at frame edges.
  * 
  * @param bbox Region bounding box
  * @param image_size Size of the image
  * @return true if region touches any border
  */
 bool touchesBorder(const cv::Rect &bbox, cv::Size image_size);
 
 /**
  * Creates colored region map for visualization.
  * Assigns random colors to regions with optional temporal consistency.
  * 
  * @param labels Label map (CV_32S)
  * @param valid_labels Vector of region IDs to colorize
  * @param dst Output color image (CV_8UC3)
  * @param region_stats Region statistics for centroid tracking (optional)
  * @param color_memory Previous frame's color assignments for persistence (optional)
  * @return 0 on success
  */
 int createColoredRegionMap(cv::Mat &labels, std::vector<int> &valid_labels,
                            cv::Mat &dst, std::vector<RegionStats> *region_stats = nullptr,
                            std::map<int, std::pair<cv::Point, cv::Vec3b>> *color_memory = nullptr);
 
 /**
  * Finds the N largest regions by area.
  * Sorts regions in descending order of size.
  * 
  * @param region_stats Vector of region statistics
  * @param N Number of largest regions to return
  * @param largest_regions Output vector of N largest regions
  * @return 0 on success
  */
 int findLargestRegions(std::vector<RegionStats> &region_stats, int N,
                        std::vector<RegionStats> &largest_regions);
 
 /**
  * Finds most central region that doesn't touch border.
  * Good strategy for single-object recognition where object is centered.
  * 
  * @param region_stats Vector of region statistics
  * @param image_size Size of the image
  * @param central_region Output most central region
  * @return 0 on success, -1 if no valid region found
  */
 int findCentralRegion(std::vector<RegionStats> &region_stats, 
                       cv::Size image_size, RegionStats &central_region);
 
 /**
  * Draws region information on image (centroids, bounding boxes, labels).
  * Flexible overlay function for debugging and visualization.
  * 
  * @param src Input/output color image (CV_8UC3)
  * @param region_stats Vector of regions to draw
  * @param draw_bbox Draw bounding boxes if true
  * @param draw_centroid Draw centroids if true
  * @param draw_label Draw region labels/area if true
  * @return 0 on success
  */
 int drawRegionInfo(cv::Mat &src, std::vector<RegionStats> &region_stats,
                    bool draw_bbox = true, bool draw_centroid = true,
                    bool draw_label = true);
 
 #endif