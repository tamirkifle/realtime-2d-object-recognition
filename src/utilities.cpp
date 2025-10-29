/**
 * Attribution: Bruce A. Maxwell
 * Modified by: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Utility functions for computing embeddings.
 * Original code by Bruce A. Maxwell, used with attribution.
 */

 #include <opencv2/opencv.hpp>
 #include "eigenspace.h"
 
 /**
  * Given the oriented bounding box information, extracts the region
  * from the original image and rotates it so the primary axis is
  * pointing right.
  * 
  * Attribution: Bruce A. Maxwell
  */
 void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, 
                         int cx, int cy, float theta, 
                         float minE1, float maxE1, float minE2, float maxE2, 
                         int debug) {
     
   cv::Mat rotatedImage;
   cv::Mat M;
 
   M = cv::getRotationMatrix2D(cv::Point2f(cx, cy), -theta*180/M_PI, 1.0);
   int largest = frame.cols > frame.rows ? frame.cols : frame.rows;
   largest = (int)(1.414 * largest);
   cv::warpAffine(frame, rotatedImage, M, cv::Size(largest, largest));
 
   if (debug) {
     cv::imshow("rotated", rotatedImage);
   }
 
   int left = cx + (int)minE1;
   int top = cy - (int)maxE2;
   int width = (int)maxE1 - (int)minE1;
   int height = (int)maxE2 - (int)minE2;
 
   if (left < 0) {
     width += left;
     left = 0;
   }
   if (top < 0) {
     height += top;
     top = 0;
   }
   if (left + width >= rotatedImage.cols) {
     width = (rotatedImage.cols-1) - left;
   }
   if (top + height >= rotatedImage.rows) {
     height = (rotatedImage.rows-1) - top;
   }
 
   if (debug) {
     printf("ROI box: %d %d %d %d\n", left, top, width, height);
   }
 
   cv::Rect objroi(left, top, width, height);
   if (debug) {
     cv::rectangle(rotatedImage, cv::Point2d(objroi.x, objroi.y), 
                   cv::Point2d(objroi.x+objroi.width, objroi.y+objroi.height), 
                   200, 4);
   }
 
   cv::Mat extractedImage(rotatedImage, objroi);
 
   if (debug) {
     cv::imshow("extracted", extractedImage);
   }
     
   extractedImage.copyTo(embimage);
 }