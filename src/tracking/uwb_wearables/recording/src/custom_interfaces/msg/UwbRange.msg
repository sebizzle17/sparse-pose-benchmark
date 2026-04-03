# includes time and frame ID (tag)
std_msgs/Header header
# endpoints of the segment
string endpoints
# measured distance between endpoints
float64 distance
# ground-truth distance between endpoints
float64 distance_gt 
# device temperature
float64 temperature
#device voltage
float64 voltage
#sequence number
uint16 sequence