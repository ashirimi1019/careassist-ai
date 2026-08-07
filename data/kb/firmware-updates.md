# Firmware Update Procedures

## Supported firmware versions

Support covers the current firmware release and one release behind it for every device family. Devices more than one release behind must be updated before a support ticket is escalated, unless the update itself is the reported failure.

## Updating device firmware

Download firmware only from the manufacturer portal and verify the file checksum shown on the download page before flashing. Connect the device to mains power for the entire update; battery-powered updates are the leading cause of failed flashes. Record the new firmware version in the device registry after the update completes.

## Recovering from a failed update

A device that will not boot after an interrupted update usually enters its bootloader recovery mode; the recovery key combination is listed on each device family page in the portal. If recovery mode cannot be entered, the mainboard requires bench service — do not retry the flash repeatedly.
