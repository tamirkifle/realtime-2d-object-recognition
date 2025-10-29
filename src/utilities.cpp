/**
 * Attribution: Bruce A. Maxwell
 * Modified by: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Utility functions for computing embeddings.
 * Original code by Bruce A. Maxwell, modified for correct coordinate handling.
 */

 #include <opencv2/opencv.hpp>
 #include "eigenspace.h"
 
 /**
  * Given the oriented bounding box information, extracts the region
  * from the original image and rotates it so the primary axis is
  * pointing right.
  * 
  * Attribution: Bruce A. Maxwell (modified for correct implementation)
  */
 void prepEmbeddingImage(cv::Mat &frame, cv::Mat &embimage, 
                         int cx, int cy, float theta, 
                         float minE1, float maxE1, float minE2, float maxE2, 
                         int debug) {
   int largest = frame.cols > frame.rows ? frame.cols : frame.rows;
   largest = (int)(1.414 * largest);
   
   int offset_x = (largest - frame.cols) / 2;
   int offset_y = (largest - frame.rows) / 2;
   
   cv::Mat paddedImage = cv::Mat(largest, largest, frame.type(), cv::Scalar(255, 255, 255));
   cv::Rect roi(offset_x, offset_y, frame.cols, frame.rows);
   frame.copyTo(paddedImage(roi));
   
   int new_cx = cx + offset_x;
   int new_cy = cy + offset_y;
   
   cv::Mat rotatedImage;
   cv::Mat M;
   
   M = cv::getRotationMatrix2D(cv::Point2f(new_cx, new_cy), theta * 180.0 / M_PI, 1.0);
   cv::warpAffine(paddedImage, rotatedImage, M, cv::Size(largest, largest), 
                  cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
 
   if (debug) {
     cv::imshow("rotated", rotatedImage);
   }
 
   int left = new_cx + (int)minE1;
   int top = new_cy + (int)minE2;
   int width = (int)(maxE1 - minE1);
   int height = (int)(maxE2 - minE2);
 
   if (left < 0) {
     width += left;
     left = 0;
   }
   if (top < 0) {
     height += top;
     top = 0;
   }
   if (left + width >= rotatedImage.cols) {
     width = (rotatedImage.cols - 1) - left;
   }
   if (top + height >= rotatedImage.rows) {
     height = (rotatedImage.rows - 1) - top;
   }
 
   if (debug) {
     printf("ROI box: %d %d %d %d\n", left, top, width, height);
   }
 
   cv::Rect objroi(left, top, width, height);
   if (debug) {
     cv::rectangle(rotatedImage, cv::Point2d(objroi.x, objroi.y), 
                   cv::Point2d(objroi.x + objroi.width, objroi.y + objroi.height), 
                   200, 4);
     cv::imshow("rotated_with_roi", rotatedImage);
   }
 
   cv::Mat extractedImage(rotatedImage, objroi);
 
   if (debug) {
     cv::imshow("extracted", extractedImage);
   }
     
   extractedImage.copyTo(embimage);
 }